"""Method registry: name -> matcher class (+ preset config overrides).

Every matcher class has a ``Config`` dataclass attribute whose defaults are the method's paper/code defaults.
To add your own method, either add a line to ``METHODS`` below, call ``register(...)`` before running, or pass
``--method package.module:ClassName`` on the command line.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import math
import types as _types
import typing
from typing import Any

from .types import ValueMatcher

# Embedding families beyond Qwen3-Embedding (semjoin.methods.embed): model, pinned Hugging Face commit, the card's text
# formats and length limit. Checked against the model cards and the repos' sentence-transformers configs 2026-12-06.
_HARRIER_Q = "Instruct: {instruction}\nQuery: {body}"   # Harrier's card: a space after "Query:" (Qwen3's has none)
_EGEMMA2 = {"backend": "st", "model": "google/embeddinggemma-2", "revision": "f9972ac22e696a105c482202646979e33e4b5a1e",
            "st_config_kwargs": {"vision_config": None, "audio_config": None}, "max_length": 8192}  # text encoder only
_FAMILIES: dict[str, dict[str, Any]] = {
    "harrier_270m": {"backend": "st", "model": "microsoft/harrier-oss-v1-270m",
                     "revision": "31de22b673913c7d658c0f03f792d77c2dcf8ebd", "query_format": _HARRIER_Q,
                     "max_length": 32768},
    "harrier_0.6b": {"backend": "st", "model": "microsoft/harrier-oss-v1-0.6b",
                     "revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee", "query_format": _HARRIER_Q,
                     "max_length": 32768},
    "harrier_27b": {"backend": "st", "model": "microsoft/harrier-oss-v1-27b",
                    "revision": "0c0fc62f6d8af9e8604cb818c412301b103a0093", "query_format": _HARRIER_Q,
                    "max_length": 32768},
    # EmbeddingGemma 2: fixed prefixes (no free instruction); the retrieval pair, and the symmetric similarity prefix
    "egemma2": {**_EGEMMA2, "query_format": "task: search result | query: {body}",
                "doc_format": "title: none | text: {body}"},
    "egemma2sym": {**_EGEMMA2, "query_format": "task: sentence similarity | query: {body}",
                   "doc_format": "task: sentence similarity | query: {body}"},
    # ModernBERT embedders (ModernBERT itself is a masked-language model): Nomic base, LightOn large, Alibaba gte base
    "mbert_base": {"backend": "st", "model": "nomic-ai/modernbert-embed-base",
                   "revision": "d556a88e332558790b210f7bdbe87da2fa94a8d8", "query_format": "search_query: {body}",
                   "doc_format": "search_document: {body}", "max_length": 8192},
    "mbert_large": {"backend": "st", "model": "lightonai/modernbert-embed-large",
                    "revision": "95a19bff4963b66d3c14fd4a20d147ebb4aaccfc", "query_format": "search_query: {body}",
                    "doc_format": "search_document: {body}", "max_length": 8192},
    "gtembert_base": {"backend": "st", "model": "Alibaba-NLP/gte-modernbert-base",
                      "revision": "e7f32e3c00f91d699e8c43b53106206bcc72bb22", "query_format": "{body}",
                      "doc_format": "{body}", "max_length": 8192},
}
_VARIANTS = {"": {}, "_ent": {"entity_type_only": True}, "_ctx": {"context": True}}
_RULES = {"": {}, "_ratio": {"rule": "ratio"}, "_autofj": {"rule": "autofj"}, "_k100": {"k": 100}}

# name -> (import path "module:Class" or the class itself, preset overrides applied before user overrides)
METHODS: dict[str, tuple[str | type, dict[str, Any]]] = {
    # simple floors
    "exact_norm": ("semjoin.methods.simple:ExactNormMatcher", {}),
    "fuzzy_nn": ("semjoin.methods.simple:FuzzyNNMatcher", {}),
    # baselines
    "autofj": ("semjoin.methods.autofj:AutoFJMatcher", {}),
    "autofj_lg": ("semjoin.methods.autofj:AutoFJMatcher", {"space": "autofj_lg"}),
    "aujoin": ("semjoin.methods.aujoin:AUJoinMatcher", {}),
    "autojoin": ("semjoin.methods.autojoin:AutoJoinMatcher", {}),
    "autojoin_fuzzy": ("semjoin.methods.autojoin:AutoJoinMatcher", {"on_no_transform": "fuzzy"}),
    "dtt": ("semjoin.methods.dtt:DTTMatcher", {}),
    "llm_join": ("semjoin.methods.llm_join:LLMJoinMatcher", {}),
    "llm_join_block": ("semjoin.methods.llm_join:LLMJoinMatcher", {"variant": "block"}),
    "llm_join_pair": ("semjoin.methods.llm_join:LLMJoinMatcher", {"restart": "pair"}),
    "llm_join_tuple": ("semjoin.methods.llm_join:LLMJoinMatcher", {"variant": "tuple"}),
    # our methods: Qwen3-Embedding nearest neighbour, without and with context (semjoin.methods.embed)
    "embed_nn": ("semjoin.methods.embed:EmbedNNMatcher", {}),
    # qwen3emb_<size>[_ctx][_ratio|_autofj]: model size, context or not, which matches are output (default top1)
    **{f"qwen3emb_{size}{'_ctx' if ctx else ''}{'' if rule == 'top1' else '_' + rule}": (
        "semjoin.methods.embed:EmbedNNMatcher",
        {"model": f"Qwen/Qwen3-Embedding-{size.upper()}", "context": ctx, "rule": rule})
       for size in ("0.6b", "4b", "8b") for ctx in (False, True) for rule in ("top1", "ratio", "autofj")},
    # _ent: entity type only (no column samples), both sides
    **{f"qwen3emb_{size}_ent{'' if rule == 'top1' else '_' + rule}": (
        "semjoin.methods.embed:EmbedNNMatcher",
        {"model": f"Qwen/Qwen3-Embedding-{size.upper()}", "entity_type_only": True, "rule": rule})
       for size in ("0.6b", "4b", "8b") for rule in ("top1", "ratio", "autofj")},
    # _k100: top1 keeping 100 candidates (recall at k, re-ranker candidates), its own run so it reuses the embeddings
    **{f"qwen3emb_{size}{var}_k100": ("semjoin.methods.embed:EmbedNNMatcher",
                                      {"model": f"Qwen/Qwen3-Embedding-{size.upper()}", **opts, "k": 100})
       for size in ("0.6b", "4b", "8b") for var, opts in _VARIANTS.items()},
    # other embedding families (semjoin-embed-models, 2026-12-06): <family>[_ent|_ctx][_ratio|_autofj|_k100]
    **{f"{fam}{var}{rule}": ("semjoin.methods.embed:EmbedNNMatcher", {**preset, **opts, **ropts})
       for fam, preset in _FAMILIES.items() for var, opts in _VARIANTS.items() for rule, ropts in _RULES.items()},
    # re-ranking the 8B context embedding's candidates (semjoin.methods.rerank): Qwen3-Reranker sizes, or the shared LLM
    **{f"qwen3rerank_{size}{'_ctx' if ctx else ''}": ("semjoin.methods.rerank:Qwen3RerankMatcher",
                                                     {"model": f"Qwen/Qwen3-Reranker-{size.upper()}", "context": ctx})
       for size in ("0.6b", "4b", "8b") for ctx in (False, True)},
    **{f"qwen3rerank_{size}_ent": ("semjoin.methods.rerank:Qwen3RerankMatcher",
                                  {"model": f"Qwen/Qwen3-Reranker-{size.upper()}", "entity_type": True})
       for size in ("0.6b", "4b", "8b")},  # _ent: entity type only, no column samples
    "llm_rerank": ("semjoin.methods.rerank:LLMRerankMatcher", {}),
    "llm_rerank_ent": ("semjoin.methods.rerank:LLMRerankMatcher", {"entity_type": True}),
    "llm_rerank_ent_letters": ("semjoin.methods.rerank:LLMRerankMatcher", {"entity_type": True, "letters_only": True}),
    # Inkling 2 (2026-12-06): its reply starts at an answer message (no thinking message), answer forced to a letter
    "llm_rerank_ent_inkling": ("semjoin.methods.rerank:LLMRerankMatcher",
                               {"entity_type": True, "letters_only": True, "prefill": "<|message_model|><|content_text|>"}),
    "llm_rerank_ctx": ("semjoin.methods.rerank:LLMRerankMatcher", {"context": True}),
}


def register(name: str, target: str | type, presets: dict[str, Any] | None = None) -> None:
    """Add a method under ``name``: a class, or an import path "module:Class". Note: a class registered at runtime is
    visible to thread workers but not to ``--executor process`` workers; use an import path for those."""
    METHODS[name] = (target, dict(presets or {}))


def _import(path: str) -> type[ValueMatcher]:
    mod, _, cls = path.partition(":")
    if not cls:
        raise ValueError(f"expected 'module:Class', got {path!r}")
    return getattr(importlib.import_module(mod), cls)


def resolve(name: str) -> tuple[type[ValueMatcher], dict[str, Any]]:
    if name in METHODS:
        target, presets = METHODS[name]
        return (target if isinstance(target, type) else _import(target)), dict(presets)
    if ":" in name:
        return _import(name), {}
    raise KeyError(f"unknown method {name!r}; known: {sorted(METHODS)}")


def build(name: str, overrides: dict[str, Any] | None = None) -> ValueMatcher:
    cls, presets = resolve(name)
    cfg_cls = getattr(cls, "Config", None)
    merged = {**presets, **(overrides or {})}
    if cfg_cls is None:
        if merged:
            raise ValueError(f"{name} has no Config but overrides were given: {merged}")
        return cls()
    return cls(make_config(cfg_cls, merged))


def make_config(cfg_cls: type, overrides: dict[str, Any]) -> Any:
    fields = {f.name: f for f in dataclasses.fields(cfg_cls)}
    hints = typing.get_type_hints(cfg_cls)
    unknown = set(overrides) - set(fields)
    if unknown:
        raise ValueError(f"unknown settings for {cfg_cls.__qualname__}: {sorted(unknown)}; "
                         f"valid: {sorted(fields)}")
    return cfg_cls(**{k: coerce(v, hints.get(k)) for k, v in overrides.items()})


def _coerce_value(v: Any, hint: Any) -> Any:
    """Check a non-string value (from a --config JSON file) against the declared type, so the same setting always
    gets the same value (and fingerprint) however it was given."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if v is None:
        if type(None) in args or hint is None or hint is Any:
            return None
        raise ValueError(f"None is not allowed for {hint}")
    types = [a for a in args if a is not type(None)] if origin in (typing.Union, _types.UnionType) else [hint]
    for t in types:
        o = typing.get_origin(t) or t
        if t is Any:
            return v
        if t is bool and isinstance(v, bool):
            return v
        if t is int and isinstance(v, int) and not isinstance(v, bool):
            return v
        if t is int and isinstance(v, float) and v.is_integer():
            return int(v)
        if t is float and isinstance(v, (int, float)) and not isinstance(v, bool):
            if not math.isfinite(v):
                raise ValueError(f"not a finite number: {v!r}")
            return float(v)
        if t is str and isinstance(v, str):
            return v.strip()  # the same as the CLI path
        if o in (list, tuple, set) and isinstance(v, (list, tuple)):
            return o(v) if o in (tuple, set) else list(v)
        if o is dict and isinstance(v, dict):
            return v
    raise ValueError(f"cannot use {v!r} ({type(v).__name__}) for {hint}")


def coerce(v: Any, hint: Any) -> Any:
    """Turn a CLI string (or a JSON value) into the field's declared type. Raises ValueError when it can't."""
    if not isinstance(v, str):
        return _coerce_value(v, hint)
    s = v.strip()
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    optional = type(None) in args
    if s.lower() in ("none", "null") and (optional or hint is None or hint is Any):
        return None
    types = [a for a in args if a is not type(None)] if origin in (typing.Union, _types.UnionType) else [hint]
    errors = []
    for t in types:
        o = typing.get_origin(t) or t
        try:
            if t is bool:
                if s.lower() in ("true", "1", "yes", "on"):
                    return True
                if s.lower() in ("false", "0", "no", "off"):
                    return False
                raise ValueError(f"not a bool: {s!r}")
            if t is int:
                try:
                    return int(s)
                except ValueError:
                    x = float(s)  # "3.0" is the same setting as 3 (as for JSON values)
                    if x.is_integer():
                        return int(x)
                    raise
            if t is float:
                x = float(s)
                if not math.isfinite(x):
                    raise ValueError(f"not a finite number: {s!r}")
                return x
            if t is str:
                return s
            if o in (list, tuple, dict, set):
                val = json.loads(s)
                if not isinstance(val, (list if o in (list, tuple, set) else dict)):
                    raise ValueError(f"expected {o.__name__}, got {type(val).__name__}")
                return o(val) if o in (tuple, set) else val
            if t is Any or t is None:
                try:
                    return json.loads(s)
                except json.JSONDecodeError:
                    return s
        except (ValueError, json.JSONDecodeError) as e:
            errors.append(str(e))
    raise ValueError(f"cannot convert {v!r} to {hint}: {'; '.join(errors) or 'unsupported type'}")


def config_dict(matcher: ValueMatcher) -> dict[str, Any]:
    cfg = getattr(matcher, "config", None)
    return dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else {}
