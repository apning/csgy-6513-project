"""One LLM client for every LLM-based method (baselines and our own): a local vLLM server behind its
OpenAI-compatible API. No hosted APIs.

Settings come from arguments or environment variables:
  SEMJOIN_LLM_BASE_URL   default http://localhost:8000/v1
  SEMJOIN_LLM_MODEL      the served model name (required for real calls)
  SEMJOIN_LLM_API_KEY    default "EMPTY" (vLLM ignores it unless started with --api-key)
  SEMJOIN_LLM_TOKENIZER  HF id or path of the served model's tokenizer (default: the model name)
  SEMJOIN_LLM_CACHE      SQLite cache file (default: ./.semjoin_cache/llm.sqlite); "off" disables it
  SEMJOIN_LLM_EXTRA_BODY JSON merged into every chat request (default turns thinking off:
                         {"chat_template_kwargs": {"enable_thinking": false}})
  SEMJOIN_LLM_CONCURRENCY default max parallel requests for *_many (default 64)

Every request/response is cached (key = hash of model + request), so interrupted GPU jobs resume and runs are
reproducible. Responses are stored in full. Each client instance keeps its own call/token counters, so give each
(method, task) its own instance; they can share one cache file.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from .. import cost as _cost

DEFAULT_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
_TOKENIZER_LOCK = threading.Lock()
_TOKENIZERS: dict[str, Any] = {}


@dataclass
class LLMResponse:
    text: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    logprobs: list[dict[str, Any]] | None = None  # per output token: {"token", "logprob", "top": {tok: lp}}
    cached: bool = False

    @property
    def truncated(self) -> bool:
        """True when generation stopped at the token limit (an overflow, never silently accepted)."""
        return self.finish_reason == "length"


@dataclass
class LLMStats:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: int = 0
    seconds: float = 0.0
    cached_prompt_tokens: int = 0       # part of the token counts replayed from the cache (not computed this run)
    cached_completion_tokens: int = 0

    def add(self, r: LLMResponse, dt: float) -> None:
        self.calls += 1
        self.cached_calls += r.cached
        if r.cached:
            self.cached_prompt_tokens += r.prompt_tokens
            self.cached_completion_tokens += r.completion_tokens
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.truncated += r.truncated
        self.seconds += dt


class _Cache:
    _locks: dict[str, threading.Lock] = {}

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.lock = _Cache._locks.setdefault(os.path.abspath(path), threading.Lock())
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=60)
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("CREATE TABLE IF NOT EXISTS llm (key TEXT PRIMARY KEY, request TEXT, response TEXT, "
                              "created REAL)")
            self.conn.commit()

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT response FROM llm WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, request: dict, response: dict) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO llm VALUES (?,?,?,?)",
                              (key, json.dumps(request), json.dumps(response), time.time()))
            self.conn.commit()


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 tokenizer: str | None = None, cache_path: str | None = None, extra_body: dict | None = None,
                 concurrency: int | None = None, timeout_s: float = 1800.0):
        env = os.environ.get
        self.model = model or env("SEMJOIN_LLM_MODEL")
        self.base_url = base_url or env("SEMJOIN_LLM_BASE_URL", "http://localhost:8000/v1")
        self.api_key = api_key or env("SEMJOIN_LLM_API_KEY", "EMPTY")
        self.tokenizer_name = tokenizer or env("SEMJOIN_LLM_TOKENIZER") or self.model
        if extra_body is None:
            eb = env("SEMJOIN_LLM_EXTRA_BODY")
            extra_body = json.loads(eb) if eb else DEFAULT_EXTRA_BODY
        self.extra_body = extra_body
        self.concurrency = concurrency or int(env("SEMJOIN_LLM_CONCURRENCY", "64"))
        self.timeout_s = timeout_s
        cache_path = cache_path or env("SEMJOIN_LLM_CACHE", os.path.join(".semjoin_cache", "llm.sqlite"))
        self.cache = None if cache_path == "off" else _Cache(cache_path)
        self.stats = LLMStats()
        self._stats_lock = threading.Lock()
        self._tok = None
        self._oai = None
        self._max_model_len: int | None = None
        reg = _cost.ACTIVE_CLIENTS.get()
        if reg is not None:  # a runner task is collecting the LLM usage of the method (semjoin.cost)
            reg.append(self)

    # ---- public API -------------------------------------------------------------------------------------------
    def chat(self, messages: Sequence[dict[str, str]], *, max_tokens: int | None = None, temperature: float = 0.0,
             stop: Sequence[str] | None = None, logprobs: int | None = None, seed: int = 0,
             extra: dict | None = None) -> LLMResponse:
        req = {"kind": "chat", "model": self.model, "messages": list(messages), "max_tokens": max_tokens,
               "temperature": temperature, "stop": list(stop) if stop else None, "logprobs": logprobs, "seed": seed,
               "extra_body": {**(self.extra_body or {}), **(extra or {})}}
        return self._cached(req)

    def complete(self, prompt: str, *, max_tokens: int | None = None, temperature: float = 0.0,
                 stop: Sequence[str] | None = None, logprobs: int | None = None, seed: int = 0,
                 extra: dict | None = None) -> LLMResponse:
        """Raw text completion (no chat template)."""
        req = {"kind": "completion", "model": self.model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": temperature, "stop": list(stop) if stop else None, "logprobs": logprobs, "seed": seed,
               "extra_body": dict(extra or {})}
        return self._cached(req)

    def chat_many(self, requests: Sequence[dict[str, Any]], max_workers: int | None = None) -> list[LLMResponse]:
        """Run several ``chat`` calls concurrently (each dict = chat kwargs). Order is preserved. Use this whenever
        calls are independent: the GPU server needs many requests in flight to stay busy."""
        return self._many(self.chat, requests, max_workers)

    def complete_many(self, requests: Sequence[dict[str, Any]], max_workers: int | None = None) -> list[LLMResponse]:
        return self._many(self.complete, requests, max_workers)

    def count_tokens(self, text: str) -> int:
        """Tokens of ``text`` under the served model's own tokenizer (no special tokens)."""
        return len(self._tokenizer().encode(text, add_special_tokens=False))

    def count_chat_tokens(self, messages: Sequence[dict[str, str]]) -> int:
        """Prompt tokens of a chat request, chat template included (thinking off, generation prompt added)."""
        tok = self._tokenizer()
        kw = dict((self.extra_body or {}).get("chat_template_kwargs") or {})
        ids = tok.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True, **kw)
        if hasattr(ids, "keys"):  # transformers 5 returns a BatchEncoding (a UserDict, not a dict)
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):  # batched form
            ids = ids[0]
        return len(ids)

    def tokenize_chat(self, messages: Sequence[dict[str, str]]) -> list[int]:
        """Token ids of a chat prompt as the SERVER renders it (its chat template, this client's
        chat_template_kwargs, generation prompt added): vLLM's /tokenize."""
        kw = dict((self.extra_body or {}).get("chat_template_kwargs") or {})
        return self._post_tokenize({"model": self.model, "messages": list(messages), "chat_template_kwargs": kw,
                                    "add_generation_prompt": True})

    def tokenize_text(self, text: str) -> list[int]:
        """Token ids of plain text under the server's tokenizer, without special tokens added (vLLM's /tokenize)."""
        return self._post_tokenize({"model": self.model, "prompt": text, "add_special_tokens": False})

    def _post_tokenize(self, body: dict[str, Any]) -> list[int]:
        import urllib.request

        url = self.base_url.rstrip("/").removesuffix("/v1") + "/tokenize"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return list(json.loads(r.read())["tokens"])

    def max_model_len(self) -> int:
        """Context window of the served model, as reported by vLLM's /v1/models."""
        if self._max_model_len is None and os.environ.get("SEMJOIN_LLM_MAX_MODEL_LEN"):
            # lets a cache-only re-run (re-scoring without a server) skip the /v1/models query
            self._max_model_len = int(os.environ["SEMJOIN_LLM_MAX_MODEL_LEN"])
        if self._max_model_len is None:
            data = self._openai().models.list().data
            m = next((d for d in data if d.id == self.model), None)
            if m is None:
                raise RuntimeError(f"server at {self.base_url} does not serve {self.model!r} (it serves "
                                   f"{[d.id for d in data]})")
            v = getattr(m, "max_model_len", None) or (m.model_extra or {}).get("max_model_len")
            if not v:
                raise RuntimeError("the server did not report max_model_len; set SEMJOIN_LLM_MAX_MODEL_LEN")
            self._max_model_len = int(v)
        return self._max_model_len

    def stats_dict(self) -> dict[str, Any]:
        d = asdict(self.stats)
        d.update(model=self.model, tokenizer=self.tokenizer_name)
        return d

    # ---- internals --------------------------------------------------------------------------------------------
    def _many(self, fn: Callable[..., LLMResponse], requests: Sequence[dict[str, Any]],
              max_workers: int | None) -> list[LLMResponse]:
        if not requests:
            return []
        with ThreadPoolExecutor(max_workers=min(max_workers or self.concurrency, len(requests))) as ex:
            return list(ex.map(lambda kw: fn(**kw), requests))

    def _cached(self, req: dict[str, Any]) -> LLMResponse:
        if not self.model:
            raise RuntimeError("no LLM model set: pass model= or set SEMJOIN_LLM_MODEL")
        # $SEMJOIN_LLM_CACHE_NAMESPACE (e.g. a model revision) separates answers of different weights served under
        # the same model name; unset, keys are unchanged
        ns = os.environ.get("SEMJOIN_LLM_CACHE_NAMESPACE")
        key = hashlib.sha256(json.dumps({**req, "namespace": ns} if ns else req, sort_keys=True).encode()).hexdigest()
        t0 = time.time()
        hit = self.cache.get(key) if self.cache else None
        if hit is not None:
            resp = LLMResponse(**{**hit, "cached": True})
        else:
            resp = self._call(req)
            # cache only finished answers: an aborted/errored response must be retried on resume, not replayed
            if self.cache and resp.finish_reason in ("stop", "length"):
                self.cache.put(key, req, {**asdict(resp), "cached": False})
        with self._stats_lock:
            self.stats.add(resp, time.time() - t0)
        return resp

    def _call(self, req: dict[str, Any]) -> LLMResponse:
        """One uncached request to the server. Tests override this (see ``FakeLLM``)."""
        client = self._openai()
        common = {k: req[k] for k in ("model", "max_tokens", "temperature", "stop", "seed") if req[k] is not None}
        if req["kind"] == "chat":
            if req["logprobs"]:
                common.update(logprobs=True, top_logprobs=req["logprobs"])
            r = client.chat.completions.create(messages=req["messages"], extra_body=req["extra_body"] or None,
                                               **common)
            ch = r.choices[0]
            lps = None
            if ch.logprobs and ch.logprobs.content:
                lps = [{"token": t.token, "logprob": t.logprob,
                        "top": {x.token: x.logprob for x in (t.top_logprobs or [])}} for t in ch.logprobs.content]
            text = ch.message.content or ""
        else:
            if req["logprobs"]:
                common.update(logprobs=req["logprobs"])
            r = client.completions.create(prompt=req["prompt"], extra_body=req["extra_body"] or None, **common)
            ch = r.choices[0]
            lps = None
            if ch.logprobs and ch.logprobs.tokens:
                tops = ch.logprobs.top_logprobs or [None] * len(ch.logprobs.tokens)
                lps = [{"token": t, "logprob": lp, "top": dict(top or {})}
                       for t, lp, top in zip(ch.logprobs.tokens, ch.logprobs.token_logprobs, tops)]
            text = ch.text or ""
        u = r.usage
        return LLMResponse(text=text, finish_reason=ch.finish_reason, prompt_tokens=u.prompt_tokens if u else 0,
                           completion_tokens=u.completion_tokens if u else 0, logprobs=lps)

    def _openai(self):
        if self._oai is None:
            from openai import OpenAI

            # up to 3 attempts of timeout_s each before an error (the GPU job's watchdog acts sooner on a hung server)
            self._oai = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s, max_retries=2)
        return self._oai

    def _tokenizer(self):
        if self._tok is None:
            if not self.tokenizer_name:
                raise RuntimeError("no tokenizer: set SEMJOIN_LLM_TOKENIZER or SEMJOIN_LLM_MODEL")
            # transformers' lazy imports are not thread-safe: 8 task threads importing at once raised
            # "cannot import name 'AutoTokenizer'" (test run, 2026-12-01). One process-wide lock + one shared
            # tokenizer per name.
            with _TOKENIZER_LOCK:
                if self.tokenizer_name not in _TOKENIZERS:
                    from transformers import AutoTokenizer

                    _TOKENIZERS[self.tokenizer_name] = AutoTokenizer.from_pretrained(self.tokenizer_name)
                self._tok = _TOKENIZERS[self.tokenizer_name]
        return self._tok


class FakeLLM(LLMClient):
    """Offline stand-in for tests: ``respond(request_dict) -> str`` produces the text. Token counts use a simple
    whitespace/punctuation tokenizer, so batching logic can be exercised without a GPU or a model download."""

    def __init__(self, respond: Callable[[dict[str, Any]], str], max_model_len: int = 32768, **kw):
        kw.setdefault("cache_path", "off")
        kw.setdefault("model", "fake-llm")
        super().__init__(**kw)
        self.respond = respond
        self._max_model_len = max_model_len
        self._tok = _SimpleTokenizer()
        self.requests: list[dict[str, Any]] = []
        self._req_lock = threading.Lock()

    def _post_tokenize(self, body: dict[str, Any]) -> list[int]:
        text = body.get("prompt") if "prompt" in body else "\n".join(m["content"] for m in body["messages"])
        return [len(w) for w in text.split()] or [0]

    def _call(self, req: dict[str, Any]) -> LLMResponse:
        with self._req_lock:
            self.requests.append(req)
        text = self.respond(req)
        for st in req.get("stop") or []:  # like the server: the answer ends at a stop string
            k = text.find(st)
            if k >= 0:
                text = text[:k]
        prompt = req.get("prompt") or "\n".join(m["content"] for m in req.get("messages", []))
        n_out = self.count_tokens(text)
        mt = req.get("max_tokens")
        finish = "length" if mt is not None and n_out > mt else "stop"
        if finish == "length":
            text = self._tok.decode_prefix(text, mt)
            n_out = mt
        n_in = len(prompt) if isinstance(prompt, list) else self.count_tokens(prompt)  # token ids or text
        return LLMResponse(text=text, finish_reason=finish, prompt_tokens=n_in, completion_tokens=n_out)

    def count_chat_tokens(self, messages: Sequence[dict[str, str]]) -> int:
        return sum(self.count_tokens(m["content"]) + 4 for m in messages) + 2


class _SimpleTokenizer:
    import re as _re

    _pat = _re.compile(r"\w+|[^\w\s]")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return self._pat.findall(text)

    def decode_prefix(self, text: str, n: int) -> str:
        toks = list(self._pat.finditer(text))
        return text if n >= len(toks) else text[: toks[n].start()] if n > 0 else ""
