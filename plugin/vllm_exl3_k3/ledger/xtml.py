# SPDX-License-Identifier: AGPL-3.0-or-later
"""Kimi K3 XTML in TOKEN space: split a rendered conversation into per-message token groups and parse one assistant message that the model
generated (reasoning, response, tool calls) without ever re-tokenizing text.

Why: the model's sampled ids are not the canonical tokenization of its own text, and re-rendering a history changes tool-call number/array
literals (the server turns `1e2` into float 100.0 and `[1,2]` into `[1, 2]` before the client echoes them) and drops the reasoning a client
does not echo. Every one of those differences moves the first mismatching prompt token, and with it the prefix-cache hit, up to the earliest affected
message. The ledger therefore replays the ids the model actually produced; this module understands just enough of the format to key them.

Format (tools/encoding_k3.py of the model repo; `_render_assistant_segments`):
  <|open|>message role="assistant"<|sep|> [<|open|>think<|sep|> REASONING <|close|>think<|sep|>] <|open|>response<|sep|> CONTENT <|close|>response<|sep|>
  [<|open|>tools<|sep|> (<|open|>call tool="NAME" index="N"<|sep|> (<|open|>argument key="K" type="T"<|sep|> TEXT <|close|>argument<|sep|>)*
   <|close|>call<|sep|>)* <|close|>tools<|sep|>] <|close|>message<|sep|> <|end_of_msg|>
The first tags up to the opening of `think` (or `response` when thinking is off) are part of the PROMPT (generation prompt); the model continues from there.
Argument values follow the vLLM parser (tool_parsers/kimi_k3_tool_parser.py `_decode_call`): type=string -> raw text, other types -> json.loads (raw on failure).
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field


class XtmlError(ValueError):
    """The token stream is not a well-formed assistant message (never recorded -- the ledger fails closed)."""


@dataclass(frozen=True)
class Specials:
    open: int = 163587          # <|open|>
    close: int = 163588         # <|close|>
    sep: int = 163589           # <|sep|>
    end: int = 163586           # <|end_of_msg|>  (also the EOS id of generation_config.json)

    @staticmethod
    def from_tokenizer(tok) -> "Specials":
        ids = tok.convert_tokens_to_ids(["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"])
        if any(i is None or i < 0 for i in ids):
            raise XtmlError(f"tokenizer lacks XTML markers: {ids}")
        return Specials(*ids)


@dataclass
class ToolCall:
    name: str
    args: dict
    index: int = 0


@dataclass
class Assistant:
    reasoning: str | None          # None when the message has no think channel (non-thinking mode)
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


_ATTR = re.compile(r'(\w+)="([^"]*)"')


def _unescape(v: str) -> str:
    return v.replace("&quot;", '"').replace("&amp;", "&")      # reverse of the encoder's order, as the vLLM parser does


def _split_tag(body: str) -> tuple[str, dict]:
    body = body.strip()
    name, _, rest = body.partition(" ")
    return name, {k: _unescape(v) for k, v in _ATTR.findall(rest)}


def scan(tokens: Sequence[int], sp: Specials, decode: Callable[[list[int]], str]) -> list[tuple[str, object]]:
    """Events: ("open", body) / ("close", body) for <|open|>..<|sep|> / <|close|>..<|sep|>, ("text", str), ("end", None)."""
    events: list[tuple[str, object]] = []
    buf: list[int] = []
    i, n = 0, len(tokens)

    def flush():
        if buf:
            events.append(("text", decode(list(buf))))
            buf.clear()

    while i < n:
        t = tokens[i]
        if t == sp.open or t == sp.close:
            flush()
            j = i + 1
            while j < n and tokens[j] != sp.sep:
                if tokens[j] in (sp.open, sp.close, sp.end):
                    raise XtmlError("marker inside a tag")
                j += 1
            if j >= n:
                raise XtmlError("unterminated tag")
            events.append(("open" if t == sp.open else "close", decode(list(tokens[i + 1:j]))))
            i = j + 1
        elif t == sp.end:
            flush()
            events.append(("end", None))
            i += 1
        elif t == sp.sep:
            raise XtmlError("stray <|sep|>")
        else:
            buf.append(t)
            i += 1
    flush()
    return events


def parse_assistant(tokens: Sequence[int], sp: Specials, decode: Callable[[list[int]], str]) -> Assistant:
    """`tokens` = generation prompt tail (from <|open|>message role="assistant") + generated ids, ending with <|end_of_msg|>."""
    stack: list[tuple[str, dict]] = []
    reasoning: str | None = None
    content: str | None = None
    calls: list[ToolCall] = []
    cur_call: ToolCall | None = None
    cur_arg: list | None = None
    ended = False
    seen_message = False
    for kind, val in scan(tokens, sp, decode):
        if ended:
            raise XtmlError("tokens after <|end_of_msg|>")
        top = stack[-1][0] if stack else None
        if kind == "open":
            name, attrs = _split_tag(val)
            ok = {None: ("message",), "message": ("think", "response", "tools"), "tools": ("call",), "call": ("argument",)}.get(top, ())
            if name not in ok:
                raise XtmlError(f"unexpected <{name}> inside <{top}>")
            if name == "message":
                if attrs.get("role") != "assistant" or seen_message:
                    raise XtmlError("not a single assistant message")
                seen_message = True
            elif name == "think":
                if reasoning is not None or content is not None:
                    raise XtmlError("think channel out of order")
                reasoning = ""
            elif name == "response":
                if content is not None:
                    raise XtmlError("two response channels")
                content = ""
            elif name == "tools":
                if content is None:
                    raise XtmlError("tools before response")
            elif name == "call":
                cur_call = ToolCall(attrs.get("tool", ""), {}, int(attrs.get("index", "0") or 0))
                if not cur_call.name:
                    raise XtmlError("call without tool name")
            elif name == "argument":
                cur_arg = [attrs.get("key", ""), attrs.get("type", "string"), ""]
            stack.append((name, attrs))
        elif kind == "text":
            if top == "think":
                reasoning += val
            elif top == "response":
                content += val
            elif top == "argument":
                cur_arg[2] += val
            elif val.strip():
                raise XtmlError(f"stray text inside <{top}>")
        elif kind == "close":
            name = val.strip()
            if not stack or stack[-1][0] != name:
                raise XtmlError(f"mismatched </{name}>")
            stack.pop()
            if name == "argument":
                key, typ, raw = cur_arg
                if typ == "string":
                    cur_call.args[key] = raw
                else:
                    try:
                        cur_call.args[key] = json.loads(raw)
                    except json.JSONDecodeError:
                        cur_call.args[key] = raw
                cur_arg = None
            elif name == "call":
                calls.append(cur_call)
                cur_call = None
        else:                                                   # end
            if stack:
                raise XtmlError("<|end_of_msg|> inside an open element")
            ended = True
    if not ended or not seen_message:
        raise XtmlError("message not terminated")
    return Assistant(reasoning, content or "", calls)


def split_groups(tokens: Sequence[int], sp: Specials) -> list[tuple[int, int]]:
    """Spans [start, end) of the message groups of a rendered prompt: every group ends with (and includes) <|end_of_msg|>; the last span is the
    open generation prompt (may be empty). Special-token ids cannot occur in user/tool text (the encoder tokenizes text without them)."""
    spans, start = [], 0
    for i, t in enumerate(tokens):
        if t == sp.end:
            spans.append((start, i + 1))
            start = i + 1
    spans.append((start, len(tokens)))
    return spans
