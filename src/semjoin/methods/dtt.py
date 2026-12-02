"""DTT (Dargahi Nobari & Rafiei, SIGMOD 2024): a fine-tuned ByT5 model rewrites each source value in the target's
format, given example (source, target) pairs; the rewrite is joined to the nearest target by edit distance.

Our own implementation of the paper's inference (Sections 4.1, 4.3, 4.4, 5.3) around the authors' released
checkpoint (``byt5-base-basic_synth_02000_10``, converted to Hugging Face format by
``scripts/setup/dtt_checkpoint.sh``). See docs/baselines-plan.md, section 1 "DTT".

Per source value s:
  * contexts: ``prompts_per_value`` (5) distinct UNORDERED subsets of ``examples_per_prompt`` (2) pairs from the
    example pool (paper Eq. 2), sampled with a seed derived from (seed, s), so a value's contexts do not depend on
    input order; if the pool has fewer distinct subsets than that, every subset is used once;
  * prompt: ``s1</tr>t1</eoe>s2</tr>t2</eoe>s</tr>`` + eos, as bytes (ByT5 ids = byte + 3; </tr> = 264,
    </eoe> = 265); inputs longer than ``max_input_length`` (500) are cut from the left, as in the authors' code;
  * generation: greedy, ``max_length`` 50 decoder tokens, repetition penalty 2.5, in large padded batches sorted by
    length (never one prompt at a time: the GPU must stay busy);
  * aggregation: majority vote over the outputs (paper Eq. 4); ties go to the output seen first;
  * join: the nearest target by Levenshtein distance over the WHOLE target column (paper Eq. 5; ties go to the
    first target in column order). Not the authors' tester.py, which compares each row only with the answers of
    rows tested so far.

Output: the ``candidates`` nearest targets per source, scored 1 - normalized edit distance (normalized by the longer
of prediction and target; optionally times the vote share). The nearest one is selected, unless ``cutoff`` is set
and its normalized distance exceeds it (DTT itself always outputs a match).

Examples: ``match(examples=...)`` wins when given. Otherwise ``examples_source="llm"`` (default) picks
``n_examples`` pairs with the shared LLM (``semjoin.methods.dtt_examples``); ``"given"`` requires ``examples``.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import os
import random
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from ..paths import semjoin_home
from ..types import Match, MatchResult, ValueMatcher

TR, EOE = "</tr>", "</eoe>"
# ByT5 ids: 0 pad, 1 eos, 2 unk, 3..258 = bytes 0..255, 259..263 = 5 extra ids, then the two added tokens
PAD_ID, EOS_ID, UNK_ID, BYTE_OFFSET = 0, 1, 2, 3
SPECIAL_IDS = {TR: 264, EOE: 265}
VOCAB_SIZE_TOKENIZER = 266          # ids >= this decode to "?" (as the authors' code does)
QMARK_ID = ord("?") + BYTE_OFFSET


def default_model_path() -> str:
    return os.environ.get("SEMJOIN_DTT_MODEL") or semjoin_home("dtt", "model")


def pick_device(device: str = "auto") -> str:
    """auto: a GPU (see _pick_gpu), else Apple's MPS, else the CPU. "cuda" is normalized to "cuda:<index>", so one
    GPU never gets two model copies or two locks."""
    import torch

    if device != "auto":
        if device == "cuda" and torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        return device
    if torch.cuda.is_available():
        return _pick_gpu(torch.cuda.device_count())
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---- serialization -------------------------------------------------------------------------------------------
def serialize(examples: Sequence[tuple[str, str]], query: str) -> str:
    """The authors' prompt format. Values are stripped: their tokenizer (transformers 4.21, used for training)
    dropped whitespace next to </tr> and </eoe>, so the model never saw it there."""
    return "".join(f"{s.strip()}{TR}{t.strip()}{EOE}" for s, t in examples) + f"{query.strip()}{TR}"


_SPLIT = (TR, EOE)


def encode(text: str) -> list[int]:
    """Byte-level ids of ``text`` (no eos), identical to ByT5Tokenizer(extra_ids=5) + [</tr>, </eoe>]."""
    ids: list[int] = []
    i = 0
    while i < len(text):
        nxt = [(text.find(tok, i), tok) for tok in _SPLIT]
        nxt = [(p, tok) for p, tok in nxt if p >= 0]
        if not nxt:
            ids.extend(b + BYTE_OFFSET for b in text[i:].encode("utf-8"))
            break
        p, tok = min(nxt)
        ids.extend(b + BYTE_OFFSET for b in text[i:p].encode("utf-8"))
        ids.append(SPECIAL_IDS[tok])
        i = p + len(tok)
    return ids


def clean_up_tokenization(text: str) -> str:
    """transformers' ``clean_up_tokenization_spaces=True``, which the authors' tester.py uses when decoding."""
    for a, b in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"),
                 (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")):
        text = text.replace(a, b)
    return text


def decode(ids: Sequence[int]) -> str:
    """Like ``tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)`` in the authors'
    tester.py, including its rare cases: if any id is outside the tokenizer's vocabulary (>= 266), their fallback
    turns every non-byte id above the bytes into "?"; otherwise <extra_id_N> (259-263) is kept as literal text
    (their add_special_tokens call drops it from the special tokens) and </tr>, </eoe> are skipped."""
    ids = [int(t) for t in ids]
    fallback = any(t >= VOCAB_SIZE_TOKENIZER for t in ids)
    out = bytearray()
    for t in ids:
        if fallback:  # their fallback tests the raw id: 3..255 are bytes, every id above 255 is "?"
            if BYTE_OFFSET <= t <= 255:
                out.append(t - BYTE_OFFSET)
            elif t > 255:
                out.append(ord("?"))
        elif BYTE_OFFSET <= t < BYTE_OFFSET + 256:
            out.append(t - BYTE_OFFSET)
        elif BYTE_OFFSET + 256 <= t < SPECIAL_IDS[TR]:
            out.extend(f"<extra_id_{t - BYTE_OFFSET - 256}>".encode())
    return clean_up_tokenization(out.decode("utf-8", errors="ignore"))


# ---- contexts, voting, join ----------------------------------------------------------------------------------
def _rng(seed: int, key: str) -> random.Random:
    h = hashlib.sha256(f"{seed}\x00{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def sample_contexts(n_pool: int, k: int, n_prompts: int, seed: int, key: str) -> list[tuple[int, ...]]:
    """``n_prompts`` distinct unordered k-subsets of range(n_pool) (each sorted), seeded by (seed, key)."""
    k = min(k, n_pool)
    if k <= 0 or n_prompts <= 0:
        return []
    total = math.comb(n_pool, k)
    rng = _rng(seed, key)
    if total <= n_prompts:
        allc = list(itertools.combinations(range(n_pool), k))
        rng.shuffle(allc)
        return allc
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[int, ...]] = []
    while len(out) < n_prompts:
        c = tuple(sorted(rng.sample(range(n_pool), k)))
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def order_contexts(ctxs: Sequence[tuple[int, ...]], seed: int, key: str) -> list[tuple[int, ...]]:
    """The examples' order inside each prompt, shuffled (seeded) as the authors' random permutations do. Pool order is
    the LLM's confidence order, so keeping subsets sorted would always put the most confident example first."""
    rng = _rng(seed, "order\x00" + key)
    out = []
    for c in ctxs:
        c = list(c)
        rng.shuffle(c)
        out.append(tuple(c))
    return out


def majority_vote(outputs: Sequence[str]) -> tuple[str, float, dict[str, int]]:
    """(winner, vote share, counts). Ties go to the output that appears first."""
    if not outputs:
        return "", 0.0, {}
    counts = Counter(outputs)
    first = {}
    for i, o in enumerate(outputs):
        first.setdefault(o, i)
    win = min(counts, key=lambda o: (-counts[o], first[o]))
    return win, counts[win] / len(outputs), dict(counts)


def nearest_targets(preds: Sequence[str], targets: Sequence[str], k: int,
                    chunk: int = 1024) -> list[list[tuple[int, int]]]:
    """For each prediction, the k nearest targets by Levenshtein distance over the whole target list:
    [(target index, distance)], nearest first, ties in target order."""
    import numpy as np
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    targets = list(targets)
    k = min(k, len(targets))
    out: list[list[tuple[int, int]]] = []
    if not targets:
        return [[] for _ in preds]
    for i in range(0, len(preds), chunk):
        D = process.cdist(list(preds[i:i + chunk]), targets, scorer=Levenshtein.distance, dtype=np.int32,
                          workers=-1)
        order = np.argsort(D, axis=1, kind="stable")[:, :k]
        for r in range(D.shape[0]):
            out.append([(int(j), int(D[r, j])) for j in order[r]])
    return out


# ---- model ---------------------------------------------------------------------------------------------------
_MODELS: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()
_GEN_LOCKS: dict[str, threading.Lock] = {}  # one generation at a time per device (tasks may run in threads)
_GEN_LOCKS_GUARD = threading.Lock()


def _gen_lock(device: str) -> threading.Lock:
    with _GEN_LOCKS_GUARD:
        return _GEN_LOCKS.setdefault(str(device), threading.Lock())


def _pick_gpu(n: int) -> str:
    """The GPU for the next generation: one that is not generating right now, preferring one that already holds the
    model (no extra copy), then the most free memory. Free memory is what spreads tasks run as separate processes
    (each process sees only its own locks and models); within a process, the locks and loaded models do."""
    import torch

    if n <= 1:
        return "cuda:0"
    loaded = {k[1] for k in _MODELS}
    best = None
    for i in range(n):
        d = f"cuda:{i}"
        try:
            free = torch.cuda.mem_get_info(i)[0]
        except Exception:
            free = 0
        key = (_gen_lock(d).locked(), d not in loaded, -free, i)
        best = key if best is None or key < best else best
    return f"cuda:{best[3]}"


def load_model(path: str, device: str, dtype: str = "float32"):
    """Load (once per process) a T5ForConditionalGeneration from a Hugging Face folder."""
    key = (os.path.abspath(path), device, dtype)
    with _MODEL_LOCK:  # imports inside the lock: transformers' lazy imports are not thread-safe
        import torch
        from transformers import T5ForConditionalGeneration

        if key not in _MODELS:
            if not os.path.isfile(os.path.join(path, "config.json")):
                raise FileNotFoundError(
                    f"no DTT model at {path}: run scripts/setup/dtt_checkpoint.sh on the cluster, or set "
                    f"SEMJOIN_DTT_MODEL / the model_path setting")
            model = T5ForConditionalGeneration.from_pretrained(path)
            _MODELS[key] = model.to(device=device, dtype=getattr(torch, dtype)).eval()
        return _MODELS[key]


def generate(model, prompts: Sequence[str], *, device: str, batch_size: int = 256, max_length: int = 50,
             repetition_penalty: float = 2.5, max_input_length: int = 500) -> tuple[list[str], dict[str, Any]]:
    """Greedy generation for every prompt, in padded batches sorted by input length (longest first).
    Returns (outputs in prompt order, stats)."""
    import torch

    enc: list[list[int]] = []
    n_trunc = 0
    for p in prompts:
        ids = encode(p)
        if len(ids) + 1 > max_input_length:  # cut from the left; eos is kept (as HF truncation_side="left")
            ids = ids[len(ids) + 1 - max_input_length:]
            n_trunc += 1
        enc.append(ids + [EOS_ID])
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    outs: list[str] = [""] * len(enc)
    n_hit_max = 0
    n_batches = 0
    n_out_tokens = 0
    tw = time.time()
    with _gen_lock(device), torch.inference_mode():
        t0 = time.time()  # after the lock: generate_seconds is this task's own GPU time, not time spent waiting
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            L = max(len(enc[i]) for i in idx)
            inp = torch.full((len(idx), L), PAD_ID, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                inp[r, :len(enc[i])] = torch.tensor(enc[i])
                att[r, :len(enc[i])] = 1
            gen = model.generate(input_ids=inp.to(device), attention_mask=att.to(device), do_sample=False,
                                 num_beams=1, max_length=max_length, repetition_penalty=repetition_penalty,
                                 decoder_start_token_id=PAD_ID, eos_token_id=EOS_ID, pad_token_id=PAD_ID)
            gen = gen.tolist()
            for r, i in enumerate(idx):
                seq = gen[r][1:]  # drop the decoder start token
                n_out_tokens += len(seq[:seq.index(EOS_ID) + 1] if EOS_ID in seq else seq)
                if EOS_ID in seq:
                    seq = seq[:seq.index(EOS_ID)]
                else:
                    n_hit_max += 1
                outs[i] = decode(seq)
            n_batches += 1
        t_end = time.time()
    stats = {"n_prompts": len(enc), "n_batches": n_batches, "batch_size": batch_size,
             "n_input_truncated": n_trunc, "n_hit_max_length": n_hit_max,
             "max_input_tokens": max((len(e) for e in enc), default=0), "generate_seconds": t_end - t0,
             "lock_wait_seconds": t0 - tw,
             "input_tokens": sum(len(e) for e in enc), "output_tokens": n_out_tokens}
    return outs, stats


# ---- the matcher ---------------------------------------------------------------------------------------------
class DTTMatcher(ValueMatcher):
    name = "dtt"
    fingerprint_env = ValueMatcher.fingerprint_env + ("SEMJOIN_DTT_MODEL",)  # see ValueMatcher.fingerprint_env

    @dataclass
    class Config:
        examples_per_prompt: int = 2       # paper: 2
        prompts_per_value: int = 5         # paper: 5 trials
        max_length: int = 50               # decoder max_length (paper/code: 50)
        repetition_penalty: float = 2.5    # code: 2.5
        max_input_length: int = 500        # code: 500 byte tokens, cut from the left
        batch_size: int = 256              # prompts per generate() call
        cutoff: float | None = None        # max normalized edit distance for `selected`; None = always select
        score_vote_share: bool = False     # score = (1 - ned) * vote share
        candidates: int = 5                # nearest targets returned per source (top one selected)
        model_path: str | None = None      # HF folder; default $SEMJOIN_DTT_MODEL or $SEMJOIN_HOME/dtt/model
        device: str = "auto"               # auto = cuda > mps > cpu
        dtype: str = "float32"             # torch dtype name; checkpoint was trained in float32
        seed: int = 0
        examples_source: str = "llm"       # "llm" (choose with the shared LLM) or "given" (match(examples=...))
        n_examples: int = 5                # example pool size chosen by the LLM
        example_sample_size: int = 30      # source values the LLM is asked about
        example_choices: int = 5           # nearest target candidates per question
        example_scorer: str = "WRatio"     # rapidfuzz scorer for those candidates

    def __init__(self, config: "DTTMatcher.Config | None" = None, *, llm=None):
        super().__init__(config or self.Config())
        if self.config.examples_source not in ("llm", "given"):
            raise ValueError("examples_source must be 'llm' or 'given'")
        self.llm = llm  # created lazily (semjoin.llm.client.LLMClient) only when examples come from the LLM

    def _examples(self, source, target, examples, context, meta) -> list[tuple[str, str]]:
        c = self.config
        if examples is not None:
            meta["examples_source_used"] = "given"
            return [(str(s), str(t)) for s, t in examples]
        if c.examples_source == "given":
            raise ValueError("examples_source='given' but match() got no examples")
        from .dtt_examples import choose_examples

        if self.llm is None:
            from ..llm.client import LLMClient

            self.llm = LLMClient()
        t0 = time.time()
        ex, info = choose_examples(source, target, self.llm, n_examples=c.n_examples,
                                   sample_size=c.example_sample_size, n_choices=c.example_choices,
                                   scorer=c.example_scorer, seed=c.seed, context=context)
        info["seconds"] = time.time() - t0
        meta["examples_source_used"] = "llm"
        meta["example_selection"] = info
        meta["warnings"].extend(info["warnings"])
        return ex

    def match(self, source: Sequence[str], target: Sequence[str], *, examples=None, context=None) -> MatchResult:
        c = self.config
        t0 = time.time()
        source, target = list(dict.fromkeys(source)), list(dict.fromkeys(target))
        meta: dict[str, Any] = {"config": asdict(c), "warnings": []}
        if not source or not target:
            meta["warnings"].append("empty source or target")
            meta["wall_time_s"] = time.time() - t0
            return MatchResult([], meta)

        pool = list(dict.fromkeys(self._examples(source, target, examples, context, meta)))
        meta["examples"] = [list(p) for p in pool]
        k = min(c.examples_per_prompt, len(pool))

        # contexts and prompts
        ctxs = {s: order_contexts(sample_contexts(len(pool), k, c.prompts_per_value, c.seed, s), c.seed, s)
                for s in source}
        prompts: list[str] = []
        owner: list[str] = []
        for s in source:
            for ctx in ctxs[s]:
                prompts.append(serialize([pool[i] for i in ctx], s))
                owner.append(s)

        outputs: dict[str, list[str]] = {s: [] for s in source}
        if prompts:
            import torch
            import transformers

            device = pick_device(c.device)
            path = c.model_path or default_model_path()
            tl = time.time()
            model = load_model(path, device, c.dtype)
            meta.update(model_path=path, device=device, load_seconds=time.time() - tl,
                        torch=torch.__version__, transformers=transformers.__version__)
            gens, gstats = generate(model, prompts, device=device, batch_size=c.batch_size,
                                    max_length=c.max_length, repetition_penalty=c.repetition_penalty,
                                    max_input_length=c.max_input_length)
            meta["generation"] = gstats
            gpu_peak = None
            if str(device).startswith("cuda"):
                # peak on this device since the process started (other tasks on the same device included)
                gpu_peak = torch.cuda.max_memory_allocated(device) / 2**20
            n_enc = n_dec = None
            if hasattr(model, "encoder") and hasattr(model, "decoder"):
                n_enc = sum(p.numel() for p in model.encoder.parameters())
                n_dec = sum(p.numel() for p in model.decoder.parameters())
            flops = None
            if n_enc and gstats.get("input_tokens") is not None:
                # encoder once per input token, decoder once per output token (~2 FLOPs per parameter each); padding,
                # the batch's extra decoding steps after an output ends, attention scores, and the cross-attention
                # K/V projections (which run per input token) are not counted: a lower bound, ~5-10% low
                flops = 2 * n_enc * gstats["input_tokens"] + 2 * n_dec * gstats.get("output_tokens", 0)
            meta["cost"] = {"local_model": "ByT5 (DTT checkpoint)", "local_model_flops": flops,
                            "local_model_encoder_params": n_enc, "local_model_decoder_params": n_dec,
                            "local_model_params":
                            sum(p.numel() for p in model.parameters()) if hasattr(model, "parameters") else None,
                            "device": str(device), "dtype": c.dtype,
                            "local_model_prompts": gstats.get("n_prompts"),
                            "local_model_input_tokens": gstats.get("input_tokens"),
                            "local_model_output_tokens": gstats.get("output_tokens"),
                            "local_model_seconds": gstats.get("generate_seconds"),
                            "local_model_load_seconds": meta["load_seconds"],
                            "gpu_peak_allocated_mib_device_process": gpu_peak,
                            "note": "local_model_load_seconds is paid by the first task on each device only"}
            cap = c.max_length - 1  # the decoder start token counts toward max_length; 1 byte = 1 token
            meta["output_cap_bytes"] = cap
            meta["n_targets_longer_than_cap"] = sum(len(t.encode("utf-8")) > cap for t in target)
            if gstats["n_hit_max_length"]:
                meta["warnings"].append(f"{gstats['n_hit_max_length']} outputs reached max_length "
                                        f"{c.max_length} (paper setting) without an end token")
            if gstats["n_input_truncated"]:
                meta["warnings"].append(f"{gstats['n_input_truncated']} prompts cut from the left to "
                                        f"{c.max_input_length} tokens")
            for s, g in zip(owner, gens):
                outputs[s].append(g)
        else:
            meta["warnings"].append("no example pairs: DTT cannot run; each source value is joined as is "
                                    "(prediction = the source value)")

        # vote and join
        tj = time.time()
        preds, shares, fallback = [], [], []
        for s in source:
            if outputs[s]:
                p, share, _ = majority_vote(outputs[s])
                fallback.append(False)
            else:
                p, share = s, 1.0
                fallback.append(True)
            preds.append(p)
            shares.append(share)
        uniq = list(dict.fromkeys(preds))
        near = dict(zip(uniq, nearest_targets(uniq, target, c.candidates)))
        ms: list[Match] = []
        for s, p, share, fb in zip(source, preds, shares, fallback):
            for rank, (j, d) in enumerate(near[p]):
                t = target[j]
                ned = d / max(len(p), len(t), 1)
                score = (1.0 - ned) * (share if c.score_vote_share else 1.0)
                ev: dict[str, Any] = {"rank": rank, "edit_distance": d, "norm_edit_distance": ned}
                if rank == 0:
                    ev.update(prediction=p, vote_share=share, outputs=outputs[s],
                              contexts=[list(x) for x in ctxs[s]])
                    if fb:
                        ev["fallback"] = "no_examples"
                selected = rank == 0 and (c.cutoff is None or ned <= c.cutoff)
                ms.append(Match(s, t, score, selected, ev))
        meta.update(n_sources=len(source), n_targets=len(target), n_examples=len(pool),
                    examples_per_prompt_used=k, join_seconds=time.time() - tj)
        if self.llm is not None and meta.get("examples_source_used") == "llm":
            meta["llm"] = self.llm.stats_dict()
        meta["wall_time_s"] = time.time() - t0
        return MatchResult(ms, meta)
