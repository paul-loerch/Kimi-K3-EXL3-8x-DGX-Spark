# SPDX-License-Identifier: AGPL-3.0-or-later
"""Accept `reasoning_content` (Kimi / Moonshot / DeepSeek convention) as an alias of `reasoning` on assistant messages (task B20, docs/REASONING-CONTENT-FIX.md).

Stock vLLM of the target image turns a request message into the conversation entry the K3 renderer sees in exactly one place,
`vllm/renderers/chat_utils/chat_message.py:parse_chat_message_content`, and that function reads ONLY `message["reasoning"]` (line 618). The alias
exists only in `ChatCompletionRequest._normalize_messages_before` (entrypoints/openai/chat_completion/protocol.py:594-596); every other request
type that renders chats (`/tokenize` = `TokenizeChatRequest`, ...) hands `reasoning_content` through unchanged and the reasoning is silently dropped:
the K3 encoding then renders an empty think channel (different ids, prefix-cache miss, off-distribution history).

This wraps `parse_chat_message_content` (looked up as a module global by `parse_chat_messages` and `parse_chat_messages_async`, which every
renderer, the K3 one and the ledger's included, calls):
  * assistant message, `reasoning` absent / None / "" and `reasoning_content` present and non-empty -> rendered with reasoning = reasoning_content;
  * both present and different -> `reasoning` wins (stock precedence), one warning per process;
  * every other message (no `reasoning_content`, other roles, non-dict) is passed through as the SAME object: rendering is unchanged.
The caller's message is never mutated (a shallow copy carries the alias). K3_REASONING_ALIAS=0 disables the patch.
"""
from __future__ import annotations

import functools
import logging
import os
from collections.abc import Mapping

log = logging.getLogger("vllm.k3")
_installed = False
_warned = False


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and v == "")


def resolve(message):
    """The message to render: `message` itself unless the alias has to be applied (then a shallow copy)."""
    global _warned
    if not isinstance(message, Mapping) or message.get("role") != "assistant" or "reasoning_content" not in message:
        return message
    rc = message.get("reasoning_content")
    if _empty(rc):
        return message
    r = message.get("reasoning")
    if _empty(r):
        out = dict(message)
        out["reasoning"] = rc
        return out
    if r != rc and not _warned:
        _warned = True
        log.warning("assistant message carries both 'reasoning' and 'reasoning_content' with different text; using 'reasoning' "
                    "(logged once per process)")
    return message


def install() -> bool:
    """Wrap vLLM's parse_chat_message_content once per process. Returns True when the wrapper is (already) in place."""
    global _installed
    if _installed:
        return True
    if os.environ.get("K3_REASONING_ALIAS", "1") == "0":
        log.info("reasoning_content alias disabled (K3_REASONING_ALIAS=0)")
        return False
    from vllm.renderers.chat_utils import chat_message as cm
    orig = getattr(cm, "parse_chat_message_content", None)
    if orig is None or not callable(orig):
        raise RuntimeError("vllm.renderers.chat_utils.chat_message.parse_chat_message_content not found (vLLM API drift)")
    if getattr(orig, "_k3_reasoning_alias", False):
        _installed = True
        return True

    @functools.wraps(orig)
    def parse_chat_message_content(message, *args, **kwargs):
        return orig(resolve(message), *args, **kwargs)

    parse_chat_message_content._k3_reasoning_alias = True
    parse_chat_message_content._k3_orig = orig
    cm.parse_chat_message_content = parse_chat_message_content
    try:                                            # the package re-export (nothing in the image calls it, keep it consistent)
        from vllm.renderers import chat_utils as cu
        if getattr(cu, "parse_chat_message_content", None) is orig:
            cu.parse_chat_message_content = parse_chat_message_content
    except Exception:                               # noqa: BLE001
        pass
    _installed = True
    log.info("reasoning_content accepted as an alias of reasoning for assistant messages (K3_REASONING_ALIAS=0 disables)")
    return True
