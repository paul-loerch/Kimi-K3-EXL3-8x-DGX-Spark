# SPDX-License-Identifier: AGPL-3.0-or-later
"""vLLM glue for the session ledger (API-server process only). Enabled with K3_LEDGER=1 (default OFF until the Tuesday live tests passed).

  * renderer: `LedgerKimiK3Renderer` replaces vLLM's `KimiK3Renderer` (renderer registry entry "kimi_k3"). After the stock rendering it cuts the
    token list into <|end_of_msg|>-terminated groups and puts the recorded ids back for every assistant message the ledger knows (reasoning,
    byte-exact tool calls, the model's own tokenization). Anything unexpected -> the stock tokens (fail closed).
  * recorder: `AsyncLLM.generate` is wrapped; when a request finishes normally (stop / tool_calls, last id <|end_of_msg|>) the ids the engine
    produced are parsed in token space and recorded under the chain key the client's echo of the message will have. Aborts, cancellations,
    length cuts and malformed output are never recorded.

Environment: K3_LEDGER=1; K3_LEDGER_DIR (persist the log; unset = memory only); K3_WEIGHTS_ID (weights identity for the version pin);
K3_LEDGER_ADOPT_WEIGHTS=1 (replay ids produced under other weights of the same tokenizer/template); K3_LEDGER_MAX_TOKENS (index size, default 16M ids = 64 MB).
"""
from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Mapping

from vllm.renderers.kimi_k3 import KimiK3Renderer, _apply_k3_thinking_kwargs

from . import core, store, xtml
from .core import splice_prompt as splice

log = logging.getLogger("vllm.k3.ledger")
_LEDGER: core.Ledger | None = None
_WRAPPED = False
_WARNED = set()


def _file_digest(path: str) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return "absent"


def _version(config, tokenizer) -> core.ModelVersion:
    import inspect
    from .. import fingerprint
    mc, cc, pc = config.model_config, config.cache_config, config.parallel_config
    root = mc.model
    try:
        tok_dir = os.path.dirname(inspect.getfile(type(tokenizer)))        # tokenization_kimi.py and encoding_k3.py are copied side by side
    except (TypeError, OSError):
        tok_dir = root
    enc = os.path.join(tok_dir, "encoding_k3.py")
    if not os.path.exists(enc):
        enc = os.path.join(root, "encoding_k3.py")
    manifest = os.path.join(root, "k3pack.json")                           # with `k3_pack.py --checksum` this pins the weight files
    return core.ModelVersion(
        weights=os.environ.get("K3_WEIGHTS_ID") or _file_digest(manifest if os.path.exists(manifest) else os.path.join(root, "config.json")),
        tokenizer=_file_digest(os.path.join(root, "tiktoken.model")) + _file_digest(os.path.join(root, "tokenizer.json")),
        template=_file_digest(enc),
        arithmetic=f"plugin{fingerprint.PLUGIN_VERSION}/vllm{fingerprint.VLLM_VERSION}/tail{os.environ.get('K3_TAIL_SNAPSHOT', '1')}",
        cache_format=f"{cc.cache_dtype}/b{cc.block_size}/dcp{pc.decode_context_parallel_size}/tp{pc.tensor_parallel_size}")


def get_ledger(config, tokenizer) -> core.Ledger:
    global _LEDGER
    if _LEDGER is None:
        d = os.environ.get("K3_LEDGER_DIR")
        _LEDGER = core.Ledger(
            _version(config, tokenizer), xtml.Specials.from_tokenizer(tokenizer), lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False),
            store=store.Store(os.path.join(d, "ledger.jsonl")) if d else None, max_tokens=int(os.environ.get("K3_LEDGER_MAX_TOKENS", 16_000_000)),
            adopt_across_weights=os.environ.get("K3_LEDGER_ADOPT_WEIGHTS") == "1")
        log.info("session ledger on: %d recorded turns, version %s%s", len(_LEDGER.index), _LEDGER.version.digest(), f", log {d}" if d else ", memory only")
    return _LEDGER


class LedgerKimiK3Renderer(KimiK3Renderer):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self._ledger = get_ledger(config, tokenizer)
        _wrap_generate()

    def _apply_chat_template(self, conversation, params):
        tokens = super()._apply_chat_template(conversation, params)
        try:
            kwargs = params.get_apply_chat_template_kwargs()
            _apply_k3_thinking_kwargs(kwargs)
            thinking = bool(kwargs.get("thinking", True))
            n_header = int(bool(kwargs.get("tools"))) + int(thinking)
            rf = params.response_format
            rf_type = rf.get("type") if isinstance(rf, Mapping) else getattr(rf, "type", rf)
            n_trailing = int(params.tool_choice in ("required", "none")) + int(rf_type in ("json_object", "json_schema"))
            out = splice(self._ledger, list(tokens), list(conversation), thinking, n_header, n_trailing)
            if out is tokens or out == tokens:
                if "shape" not in _WARNED and len(xtml.split_groups(tokens, self._ledger.sp)) - 1 != n_header + len(conversation) + n_trailing:
                    _WARNED.add("shape")
                    log.warning("ledger: prompt group structure not understood (header %d, messages %d, trailing %d); stock rendering used", n_header,
                                len(conversation), n_trailing)
            return out
        except Exception:                                      # noqa: BLE001  (fail closed: the stock tokens are always valid)
            if "exc" not in _WARNED:
                _WARNED.add("exc")
                log.exception("ledger replay failed; stock rendering used (logged once)")
            return tokens


def _wrap_generate() -> None:
    global _WRAPPED
    if _WRAPPED:
        return
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    orig = AsyncLLM.generate

    async def generate(self, prompt, sampling_params, request_id, *args, **kwargs):
        ids = prompt.get("prompt_token_ids") if isinstance(prompt, Mapping) else None
        delta = getattr(sampling_params, "output_kind", None) == RequestOutputKind.DELTA
        acc: list = []
        last = None
        agen = orig(self, prompt, sampling_params, request_id, *args, **kwargs)
        try:
            async for out in agen:
                last = out
                if delta and len(out.outputs) == 1:
                    acc.extend(out.outputs[0].token_ids)
                yield out
        finally:
            await agen.aclose()                                # a disconnect must still abort the engine request exactly as without the wrapper
        # reaching this line means the generator ran to completion (an abort/cancel raises before it)
        try:
            if _LEDGER is not None and ids is not None and last is not None and last.finished and len(last.outputs) == 1:
                o = last.outputs[0]
                gen = acc if delta else list(o.token_ids)
                t = _LEDGER.finish(ids, gen, o.finish_reason)
                log.info("[k3 ledger] request %s finish=%s: %s (generated %d ids; recorded %d, rejected %d, replayed %d, missed %d)", request_id, o.finish_reason,
                         "recorded" if t is not None else "NOT recorded", len(gen), _LEDGER.stats["recorded"], _LEDGER.stats["rejected"], _LEDGER.stats["replayed"],
                         _LEDGER.stats["missed"])
        except Exception:                                      # noqa: BLE001
            log.exception("ledger record failed (ignored)")

    AsyncLLM.generate = generate
    _WRAPPED = True
    log.info("ledger recorder installed on AsyncLLM.generate")
