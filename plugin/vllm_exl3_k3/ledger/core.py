# SPDX-License-Identifier: AGPL-3.0-or-later
"""Token-faithful history for the K3 growing session.

Model: a conversation is a chain of messages. Each message gets a KEY that depends only on what a client can echo back (role, visible content,
tool calls with canonical JSON arguments, tool_call_id) and the chain key of message i is H(chain key of message i-1, key i), seeded with a context
key (thinking on/off + tokenizer/template version). An assistant turn the engine finished is recorded as the exact token group the model saw
(generation prompt tail + generated ids) under the chain key it will have once the client echoes it. When a later request arrives, every assistant
message whose chain key is known gets its recorded group instead of the template's re-rendering. Unknown messages (client edits, sessions
started elsewhere, reasoning that differs from the record) fall back to the template -- the ledger fails closed, a miss only costs recompute.

Invariants (tested): append-only (a record is never mutated), only completed well-formed turns are recorded, replay never changes the token groups
of user/tool/system messages, a changed message changes every later chain key (an edit cannot be followed by stale replays), versions are explicit.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from array import array
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from . import xtml

BLOCK = 768          # hash / mamba block of the target engine configuration


def _h(*parts: str) -> str:
    m = hashlib.sha256()
    for p in parts:
        m.update(p.encode("utf-8"))
        m.update(b"\x1f")
    return m.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------- versions
@dataclass(frozen=True)
class ModelVersion:
    """Everything that decides whether recorded tokens / cached state are still meaningful. They travel together; a session is pinned to one."""
    weights: str            # content hash of the pack manifest (k3pack.json checksums)
    tokenizer: str          # tokenizer.json / tiktoken.model hash
    template: str           # hash of encoding_k3.py (the "chat template")
    arithmetic: str         # plugin version + kernel build + engine patch set (fingerprint)
    cache_format: str       # KV / state layout id (block sizes, dtype, DCP)

    def digest(self) -> str:
        return _h("v1", self.weights, self.tokenizer, self.template, self.arithmetic, self.cache_format)[:24]

    def token_digest(self) -> str:
        """Recorded token ids stay valid as long as these two agree (the weights may change, the ids are still the history)."""
        return _h("t1", self.tokenizer, self.template)[:24]


class VersionMismatch(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------- message keys
def norm_text(x) -> str:
    return "" if x is None else str(x).strip()


def content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:                                    # OpenAI content parts
        if isinstance(p, Mapping):
            parts.append(str(p.get("text", "")) if p.get("type", "text") in ("text", "input_text") else f"<{p.get('type')}>")
        else:
            parts.append(str(p))
    return "".join(parts)


def _norm_num(v):
    """Integral floats become ints (JS clients turn 100.0 into 100 on a parse/stringify round trip; Python turns 1e2 into 100.0)."""
    if isinstance(v, float):
        return int(v) if v.is_integer() and abs(v) < 2 ** 53 else v
    if isinstance(v, dict):
        return {k: _norm_num(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm_num(x) for x in v]
    return v


def canon_json(v) -> str:
    return json.dumps(_norm_num(v), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canon_args(args) -> str:
    """Canonical form of a tool-call arguments value: JSON strings are parsed and re-dumped with sorted keys and no spaces, so every
    re-serialization a client or server applies (spaces, 1e2 vs 100.0, key order) maps to the same key; unparseable text stays as is."""
    if args is None or args == "":
        return "{}"
    if isinstance(args, str):
        try:
            return canon_json(json.loads(args))
        except ValueError:
            return args
    return canon_json(args)


def msg_key(m: Mapping) -> str:
    role = m.get("role")
    calls = []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function", tc) if isinstance(tc, Mapping) else {}
        calls.append([str(fn.get("name", "")), canon_args(fn.get("arguments"))])
    body = {"r": role, "c": norm_text(content_text(m.get("content"))), "t": calls}
    if role == "tool":
        body["id"] = m.get("tool_call_id", m.get("id"))
        body["n"] = m.get("tool", m.get("name"))
    elif m.get("name"):
        body["n"] = m.get("name")
    return _h("m1", canon_json(body))


def client_reasoning(m: Mapping) -> str | None:
    r = m.get("reasoning_content")
    if r is None:
        r = m.get("reasoning")
    return None if r is None or str(r).strip() == "" else str(r).strip()


def context_key(version: ModelVersion, thinking: bool) -> str:
    return _h("ctx1", version.token_digest(), "think" if thinking else "nothink")


def chain_next(prev: str, key: str) -> str:
    return _h("c1", prev, key)


# ---------------------------------------------------------------------------------------------------------------------- turns
def pack_tokens(tokens: Sequence[int]) -> str:
    a = array("I", tokens)
    if sys.byteorder == "big":
        a.byteswap()
    return base64.b64encode(a.tobytes()).decode("ascii")


def unpack_tokens(s: str) -> array:
    a = array("I")
    a.frombytes(base64.b64decode(s))
    if sys.byteorder == "big":
        a.byteswap()
    return a


@dataclass
class Turn:
    chain: str                       # chain key AFTER this assistant message
    parent: str                      # chain key before it
    tokens: array                    # generation-prompt tail + generated ids (ends with <|end_of_msg|>)
    reasoning: str | None
    content: str
    tool_names: tuple
    finish: str
    ver: str                         # full ModelVersion digest the turn was produced under
    tver: str                        # token digest (tokenizer + template)
    seq: int = 0

    def to_record(self) -> dict:
        return {"t": "turn", "chain": self.chain, "parent": self.parent, "tok": pack_tokens(self.tokens), "reasoning": self.reasoning,
                "content": self.content, "tools": list(self.tool_names), "fin": self.finish, "ver": self.ver, "tver": self.tver, "seq": self.seq}

    @staticmethod
    def from_record(r: Mapping) -> "Turn":
        return Turn(r["chain"], r["parent"], unpack_tokens(r["tok"]), r.get("reasoning"), r.get("content", ""), tuple(r.get("tools", ())),
                    r.get("fin", "stop"), r["ver"], r["tver"], r.get("seq", 0))


class TurnIndex:
    """chain key -> Turn, bounded by total tokens (least recently used turns go first; the persisted log keeps them)."""

    def __init__(self, max_tokens: int = 16_000_000):
        self.max_tokens = max_tokens
        self._d: OrderedDict[str, Turn] = OrderedDict()
        self.total = 0

    def __len__(self):
        return len(self._d)

    def get(self, chain: str) -> Turn | None:
        t = self._d.get(chain)
        if t is not None:
            self._d.move_to_end(chain)
        return t

    def put(self, t: Turn) -> bool:
        """False if a turn with this chain key already exists (append-only: the first record wins and is never changed)."""
        if t.chain in self._d:
            self._d.move_to_end(t.chain)
            return False
        self._d[t.chain] = t
        self.total += len(t.tokens)
        while self.total > self.max_tokens and len(self._d) > 1:
            _, old = self._d.popitem(last=False)
            self.total -= len(old.tokens)
        return True


# ---------------------------------------------------------------------------------------------------------------------- replay
@dataclass
class ReplayResult:
    groups: list                       # per message: the token group to use (list[int])
    chain_keys: list                   # chain key after each message
    chain_before_generation: str
    replayed: int = 0                  # assistant messages served from the ledger
    exact: int = 0                     # ... of which the template would have produced the same ids anyway
    missed: int = 0                    # assistant messages without a record (template rendering used)
    reasoning_conflicts: int = 0       # client sent reasoning that differs from the record (treated as an edit)
    stale_version: int = 0
    notes: list = field(default_factory=list)


def replay(index: TurnIndex, ctx: str, messages: Sequence[Mapping], groups: Sequence[Sequence[int]], *, tver: str, adopt_across_weights: bool = False,
           ver: str | None = None) -> ReplayResult:
    """`groups[i]` = the template's token group for messages[i] (one <|end_of_msg|>-terminated group per message)."""
    if len(groups) != len(messages):
        raise ValueError(f"{len(groups)} groups for {len(messages)} messages")
    out, keys = [list(g) for g in groups], []
    chain = ctx
    res = ReplayResult(out, keys, ctx)
    for i, m in enumerate(messages):
        chain = chain_next(chain, msg_key(m))
        keys.append(chain)
        if m.get("role") != "assistant":
            continue
        t = index.get(chain)
        if t is None:
            res.missed += 1
            continue
        if t.tver != tver or (not adopt_across_weights and ver is not None and t.ver != ver):
            res.stale_version += 1
            res.missed += 1
            continue
        cr = client_reasoning(m)
        if cr is not None and cr != norm_text(t.reasoning):
            res.reasoning_conflicts += 1                  # the client edited the reasoning: honour the edit, render from the message
            res.missed += 1
            continue
        res.replayed += 1
        if list(t.tokens) == out[i]:
            res.exact += 1
        out[i] = list(t.tokens)
    res.chain_before_generation = chain
    return res


# ---------------------------------------------------------------------------------------------------------------------- checkpoints
def prefix_hash(tokens: Sequence[int], n: int, block: int = BLOCK) -> str:
    """Chained digest of tokens[:n] in `block`-sized steps (the same chaining idea as the engine's prefix cache; independent value)."""
    if n > len(tokens):
        raise ValueError("prefix longer than the token list")
    h = hashlib.blake2b(digest_size=16)
    for s in range(0, n, block):
        a = array("I", tokens[s:min(s + block, n)])
        if sys.byteorder == "big":
            a.byteswap()
        h.update(a.tobytes())
        h.update(b"|")
    return h.hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    """Identity of a recurrent-state snapshot: the exact token prefix AND the KV extent it belongs to (the MLA latent cache holds the same
    number of positions), under one model version. Only COMMITTED turns are checkpointed (see Ledger.checkpoint)."""
    ver: str
    n_tokens: int
    kv_extent: int
    prefix: str

    def check(self, ver: str, tokens: Sequence[int]) -> str | None:
        if ver != self.ver:
            return f"model version {ver} != checkpoint version {self.ver}"
        if self.kv_extent != self.n_tokens:
            return f"kv extent {self.kv_extent} != tokens {self.n_tokens}"
        if len(tokens) < self.n_tokens:
            return f"history has {len(tokens)} tokens, checkpoint needs {self.n_tokens}"
        if prefix_hash(tokens, self.n_tokens) != self.prefix:
            return "token prefix differs from the checkpointed one"
        return None


# ---------------------------------------------------------------------------------------------------------------------- facade
class Ledger:
    """Used by the vLLM glue (hook.py) and by tests: replay() before generation, finish() after it. Thread-safe enough for one API process
    (calls come from the asyncio loop and the renderer's executor thread; the index is guarded by a lock)."""

    def __init__(self, version: ModelVersion, specials: xtml.Specials, decode: Callable[[list], str], store=None, max_tokens: int = 16_000_000,
                 adopt_across_weights: bool = False, append_end: bool = True):
        import threading
        self.version, self.sp, self.decode = version, specials, decode
        self.store = store
        self.index = TurnIndex(max_tokens)
        self.adopt = adopt_across_weights
        self.append_end = append_end
        self._lock = threading.RLock()
        self._pending: OrderedDict[str, tuple] = OrderedDict()
        self._seq = 0
        self.stats = {"replayed": 0, "exact": 0, "missed": 0, "recorded": 0, "rejected": 0, "reasoning_conflicts": 0, "stale_version": 0, "appended_end": 0}
        if store is not None:
            for rec in store.load():
                if rec.get("t") == "turn":
                    t = Turn.from_record(rec)
                    self.index.put(t)
                    self._seq = max(self._seq, t.seq)

    # ---- before generation
    def replay(self, messages, groups, thinking: bool) -> ReplayResult:
        with self._lock:
            r = replay(self.index, context_key(self.version, thinking), messages, groups, tver=self.version.token_digest(),
                       adopt_across_weights=self.adopt, ver=self.version.digest())
            for k in ("replayed", "exact", "missed", "reasoning_conflicts", "stale_version"):
                self.stats[k] += getattr(r, k)
            return r

    @staticmethod
    def _fp(prompt_tokens: Sequence[int]) -> str:
        a = array("I", prompt_tokens)
        if sys.byteorder == "big":
            a.byteswap()
        return hashlib.blake2b(a.tobytes(), digest_size=16).hexdigest()

    def note_prompt(self, prompt_tokens: Sequence[int], chain_before: str, gen_prompt_len: int, thinking: bool) -> None:
        """Remember how a prompt was assembled so finish() can build the turn from the ids the engine returns."""
        fp = self._fp(prompt_tokens)
        with self._lock:
            self._pending[fp] = (chain_before, list(prompt_tokens[len(prompt_tokens) - gen_prompt_len:]), thinking)
            while len(self._pending) > 256:
                self._pending.popitem(last=False)

    # ---- after generation
    def finish(self, prompt_tokens: Sequence[int], generated: Sequence[int], finish_reason: str | None) -> Turn | None:
        """Record a COMPLETED assistant turn. Returns None (and counts a rejection) for anything else: aborted / length-cut / malformed output
        is never recorded, so the ledger holds committed state only."""
        with self._lock:
            ent = self._pending.pop(self._fp(prompt_tokens), None)
        if ent is None or finish_reason not in ("stop", "tool_calls") or not generated:
            self.stats["rejected"] += 1
            return None
        if generated[-1] != self.sp.end:
            # Some serving paths do not return the stop token in token_ids. A normal stop ends the message there, and a well-formed message
            # parses only with it, so it is appended (the engine never processed that last id; the cache simply ends one token earlier).
            # A request cut by a stop STRING or by the length limit stops mid-structure and fails the parse below.
            if not self.append_end or finish_reason != "stop":
                self.stats["rejected"] += 1
                return None
            generated = list(generated) + [self.sp.end]
            self.stats["appended_end"] += 1
        chain_before, gen_prompt, thinking = ent
        toks = array("I", list(gen_prompt) + list(generated))
        try:
            a = xtml.parse_assistant(toks, self.sp, self.decode)
        except xtml.XtmlError:
            self.stats["rejected"] += 1
            return None
        if thinking != (a.reasoning is not None):
            self.stats["rejected"] += 1                 # channel layout does not match the mode the prompt was rendered for
            return None
        key = msg_key({"role": "assistant", "content": a.content, "tool_calls": [{"function": {"name": c.name, "arguments": c.args}} for c in a.tool_calls]})
        with self._lock:
            self._seq += 1
            t = Turn(chain_next(chain_before, key), chain_before, toks, a.reasoning, a.content, tuple(c.name for c in a.tool_calls), finish_reason or "stop",
                     self.version.digest(), self.version.token_digest(), self._seq)
            if self.index.put(t):
                if self.store is not None:
                    self.store.append(t.to_record())
                self.stats["recorded"] += 1
            return t


def splice_prompt(ledger: "Ledger", tokens: list, conversation: Sequence[Mapping], thinking: bool, n_header: int, n_trailing: int) -> list:
    """Stock-rendered prompt in, ledger-faithful prompt out. `tokens` = the renderer's ids: n_header header groups, one group per conversation
    message, n_trailing trailing system groups, then the open generation prompt. Any structural surprise returns `tokens` unchanged."""
    spans = xtml.split_groups(tokens, ledger.sp)
    m = len(conversation)
    if m == 0 or len(spans) - 1 != n_header + m + n_trailing:
        return tokens
    msg_spans = spans[n_header:n_header + m]
    r = ledger.replay(conversation, [tokens[a:b] for a, b in msg_spans], thinking)
    out = list(tokens[:msg_spans[0][0]])
    for g in r.groups:
        out.extend(g)
    out.extend(tokens[msg_spans[-1][1]:])
    gp_len = spans[-1][1] - spans[-1][0]
    if gp_len > 0:
        ledger.note_prompt(out, r.chain_before_generation, gp_len, thinking)
    return out
