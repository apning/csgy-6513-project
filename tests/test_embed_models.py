"""The other embedding families (semjoin-embed-models): exact texts per family, the registry, the encoders' batching
and padding sides, the encoder-version hash, the embedding store, the ``semjoin embed`` job, and runs read from the
store (scores and cost equal to the in-process run). Fake models only: no download."""
import json
import os
import threading

import numpy as np
import pytest

from semjoin import cost as costmod
from semjoin import embed_job as J
from semjoin import embstore, registry, runner
from semjoin import encoders as ENC
from semjoin.methods import embed as E
from semjoin.methods.embed import INSTRUCTION, EmbedNNMatcher

FAMILY_FORMATS = {  # (query, document) with body "B"; from the model cards (README table)
    "harrier_270m": (f"Instruct: {INSTRUCTION}\nQuery: B", "B"),
    "harrier_0.6b": (f"Instruct: {INSTRUCTION}\nQuery: B", "B"),
    "harrier_27b": (f"Instruct: {INSTRUCTION}\nQuery: B", "B"),
    "egemma2": ("task: search result | query: B", "title: none | text: B"),
    "egemma2sym": ("task: sentence similarity | query: B", "task: sentence similarity | query: B"),
    "mbert_base": ("search_query: B", "search_document: B"),
    "mbert_large": ("search_query: B", "search_document: B"),
    "gtembert_base": ("B", "B"),
}
CTX = {"task": "T", "entity_type": "Galaxy"}


# ---- texts --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fam", sorted(FAMILY_FORMATS))
def test_exact_texts_per_family_and_variant(fam):
    q, d = FAMILY_FORMATS[fam]
    src, tgt = ["NGC 224", "M33"], ["Andromeda Galaxy", "Triangulum Galaxy", "Whirlpool"]
    p = registry.build(fam + "_autofj", {"dtype": "bfloat16"}).plan_texts(src, tgt, CTX)
    assert p["source"] == [q.replace("B", s) for s in src]
    assert p["target"] == [d.replace("B", t) for t in tgt]
    assert p["source_ref"] == [d.replace("B", s) for s in src]  # the AutoFJ rule's reference form = document form
    p = registry.build(fam + "_ent", {"dtype": "bfloat16"}).plan_texts(src, tgt, CTX)
    assert p["source"][0] == q.replace("B", "Entity type: Galaxy\nValue: NGC 224")
    assert p["target"][1] == d.replace("B", "Entity type: Galaxy\nValue: Triangulum Galaxy")
    p = registry.build(fam + "_ctx", {"dtype": "bfloat16"}).plan_texts(src, tgt, CTX)
    body = p["source"][0][len(q.split("B")[0]):]
    assert body.startswith("Entity type: Galaxy\nOther values in this column: M33\n"
                           "Values in the column it is matched with: ") and body.endswith("\nValue: NGC 224")
    assert p["target"][0].startswith(d.split("B")[0] + "Entity type: Galaxy\n")


def test_qwen3_texts_unchanged():
    p = registry.build("qwen3emb_0.6b_autofj", {"dtype": "bfloat16"}).plan_texts(["a"], ["b", "c"], CTX)
    assert p["source"] == [f"Instruct: {INSTRUCTION}\nQuery:a"] and p["target"] == ["b", "c"]
    assert p["source_ref"] == ["a"]


def test_format_with_braces_in_values_and_bad_formats():
    assert E.format_text("search_query: {body}", "I", "x {body} {instruction}") == "search_query: x {body} {instruction}"
    with pytest.raises(ValueError):
        E.format_text("no body here", "I", "x")
    with pytest.raises(ValueError):
        EmbedNNMatcher(EmbedNNMatcher.Config(query_format="{body} {body}"))


# ---- registry -----------------------------------------------------------------------------------------------------
def test_registry_has_every_new_run_with_pinned_settings():
    fams = list(FAMILY_FORMATS)
    names = [f"{f}{v}{r}" for f in fams for v in ("", "_ent", "_ctx") for r in ("", "_ratio", "_autofj", "_k100")]
    assert len(names) == 96 and all(n in registry.METHODS for n in names)
    q3 = [f"qwen3emb_{s}{v}_k100" for s in ("0.6b", "4b", "8b") for v in ("", "_ent", "_ctx")]
    assert all(n in registry.METHODS for n in q3)
    for n in names:
        c = registry.build(n, {}).config
        assert c.backend == "st" and len(c.revision) == 40
        assert c.k == (100 if n.endswith("_k100") else 5)
        assert c.rule == ("ratio" if n.endswith("_ratio") else "autofj" if n.endswith("_autofj") else "top1")
    c = registry.build("egemma2", {}).config
    assert c.st_config_kwargs == {"vision_config": None, "audio_config": None} and c.max_length == 8192
    assert registry.build("harrier_27b", {}).config.max_length == 32768
    # the Qwen3 runs keep the validated encoder and the parent experiment's settings
    c = registry.build("qwen3emb_0.6b_ctx", {}).config
    assert (c.backend, c.revision, c.k, c.max_batch_tokens) == ("qwen3", None, 5, 131072)


def test_store_needs_an_explicit_dtype():
    with pytest.raises(ValueError, match="dtype"):
        registry.build("gtembert_base", {"store": "/x"})
    registry.build("gtembert_base", {"store": "/x", "dtype": "bfloat16"})


# ---- batching and padding -----------------------------------------------------------------------------------------
def _pool_first_and_last(inp, att):
    """A fake model's output: [first real token, last real token, length] per row, wherever the padding is."""
    import torch

    L = att.shape[1]
    first = att.float().argmax(dim=1)
    last = L - 1 - att.flip(1).float().argmax(dim=1)
    r = torch.arange(inp.shape[0])
    return torch.stack([inp[r, first].float(), inp[r, last].float(), att.sum(1).float()], dim=1)


@pytest.mark.parametrize("side", ["left", "right"])
def test_padding_side_keeps_every_text_intact(side):
    import torch

    ids = [[5, 6, 7], [9], [1, 2, 3, 4, 8], [3, 3]]
    seen = []

    def fwd(inp, att):
        seen.append((inp.clone(), att.clone()))
        return _pool_first_and_last(inp, att)

    out, st = ENC.run_batches(ids, pad_id=0, device="cpu", forward=fwd, max_batch_tokens=100, max_batch_size=100,
                              padding_side=side)
    assert out.tolist() == [[x[0], x[-1], len(x)] for x in ids]
    inp, att = seen[0]
    row = [i for i in range(4) if att[i].sum() == 1][0]  # the one-token text
    assert (att[row, -1] == 1) == (side == "left") and (att[row, 0] == 1) == (side == "right")
    assert st["padded_tokens"] == 5 * 4 and st["input_tokens"] == 11
    with pytest.raises(ValueError):
        ENC.run_batches(ids, pad_id=0, device="cpu", forward=fwd, max_batch_tokens=100, max_batch_size=100,
                        padding_side="middle")
    assert torch.is_tensor(inp)


def test_alone_equals_in_a_mixed_batch_and_small_budgets():
    ids = [[i + 1] * (i % 7 + 1) for i in range(40)]
    alone = np.vstack([ENC.run_batches([x], pad_id=0, device="cpu", forward=_pool_first_and_last,
                                       max_batch_tokens=64, max_batch_size=64, padding_side="right")[0] for x in ids])
    together, st = ENC.run_batches(ids, pad_id=0, device="cpu", forward=_pool_first_and_last, max_batch_tokens=16,
                                   max_batch_size=64, padding_side="right")
    assert np.array_equal(alone, together) and st["n_batches"] > 3


def test_length_limit_never_cuts():
    with pytest.raises(ValueError, match="never cut"):
        ENC.check_lengths([[1] * 10, [1] * 3], 9)
    ENC.check_lengths([[1] * 9], 9)


def test_st_limit():
    assert ENC.st_limit(8192, 10**30) == 8192 and ENC.st_limit(8192, None) == 8192
    assert ENC.st_limit(32768, 8192) == 8192 and ENC.st_limit(8192, 0) == 8192


# ---- encoder version ----------------------------------------------------------------------------------------------
def test_encoder_version_covers_the_encoders_only():
    spec = ENC.EncoderSpec("st", "m", "r")
    src = open(ENC.__file__, encoding="utf-8").read()
    v = {"torch": "1", "transformers": "2", "sentence-transformers": "3", "tokenizers": "4"}
    base = ENC.encoder_version(spec, src=src, versions=v)
    assert ENC.encoder_version(spec, versions=v) == base  # hashes this file, as read from disk
    assert ENC.encoder_version(spec, src=src + "\n# a fix", versions=v) != base  # any encoder change: new keys
    assert ENC.encoder_version(spec, src=src, versions={**v, "transformers": "2.1"}) != base
    for change in ({"dtype": "float32"}, {"max_length": 4096}, {"revision": "r2"}, {"backend": "qwen3"},
                   {"config_kwargs": (("a", None),)}):
        import dataclasses

        assert ENC.encoder_version(dataclasses.replace(spec, **change), src=src, versions=v) != base
    # the matcher, its rules and the store live elsewhere: editing them cannot change the hash
    assert "def autofj_select" not in src and "def nearest" not in src and "class EmbedNNMatcher" not in src
    imports = [x.strip() for x in src.splitlines() if x.strip().startswith(("import ", "from "))]
    assert not [x for x in imports if "semjoin" in x or x.startswith("from .")], imports  # no project imports


# ---- the store ----------------------------------------------------------------------------------------------------
def _unit(n, d=8, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_store_put_get_validate(tmp_path):
    spec = ENC.EncoderSpec("st", "org/model", "r")
    texts = ["a", "b", "c"]
    k = embstore.key(spec, "v1", texts)
    assert k != embstore.key(spec, "v2", texts) and k != embstore.key(spec, "v1", ["a", "b", "c "])
    assert embstore.key(spec, "v1", ["ab", "c"]) != embstore.key(spec, "v1", ["a", "bc"])
    assert embstore.get(str(tmp_path), spec, k) is None and not embstore.exists(str(tmp_path), spec, k)
    a = _unit(3)
    embstore.put(str(tmp_path), spec, k, a, {"x": 1})
    got, rec = embstore.get(str(tmp_path), spec, k, 3)
    assert np.array_equal(got, a) and rec["x"] == 1 and rec["shape"] == [3, 8] and rec["key"] == k
    assert not [f for f in os.listdir(os.path.dirname(embstore.paths(str(tmp_path), spec, k)[0])) if ".tmp" in f]
    with pytest.raises(ValueError, match="rows for"):
        embstore.get(str(tmp_path), spec, k, 4)
    np.save(embstore.paths(str(tmp_path), spec, k)[0], a * 2)  # not unit norm
    with pytest.raises(ValueError, match="norms"):
        embstore.get(str(tmp_path), spec, k, 3)
    b = a.copy()
    b[0, 0] = np.nan
    assert "non-finite values" in embstore.validate(b, {"shape": [3, 8]})


def test_store_entry_without_its_record_does_not_exist(tmp_path):
    spec = ENC.EncoderSpec("st", "org/model")
    npy, js = embstore.paths(str(tmp_path), spec, "k")
    os.makedirs(os.path.dirname(npy))
    np.save(npy, _unit(2))
    assert embstore.get(str(tmp_path), spec, "k") is None


# ---- a fake model, in the shape of semjoin.encoders.Loaded --------------------------------------------------------
class FakeLoaded:
    """Deterministic 64-dim vectors from character trigrams of the text after its last marker; tokens = characters."""

    def __init__(self, spec, device, limit=10**6, fail_on=None):
        self.spec, self.device, self.limit, self.fail_on = spec, device, limit, fail_on
        self.info = {"n_params": 1000, "n_params_no_embed": 600, "commit": "c" * 40, "load_seconds": 0.0,
                     "pad_id": 0, "padding_side": "right"}
        self.tok_threads: set = set()
        self.obj = None

    def tokenize(self, texts):
        self.tok_threads.add(threading.current_thread().name)
        return [[ord(c) % 250 + 1 for c in t] for t in texts]

    def encode(self, texts, ids=None):
        if self.fail_on and any(self.fail_on in t for t in texts):
            raise ValueError("fake failure")
        ids = ids if ids is not None else self.tokenize(texts)
        ENC.check_lengths(ids, self.limit)
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            v = t.rsplit("Value: ", 1)[-1].split(": ")[-1].lower()
            for j in range(max(1, len(v) - 2)):
                out[i, hash(v[j:j + 3]) % 64] += 1
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        n = sum(len(x) for x in ids)
        return out, {"n_texts": len(texts), "input_tokens": n, "padded_tokens": n, "max_input_tokens": 1,
                     "n_batches": 1, "encode_seconds": 0.01 * len(texts), "lock_wait_seconds": 0.0, "oom_splits": 0}


TASKS = ["Galaxy", "Amphibian"]


def _fake_loader(made):
    def load(spec, device):
        ld = FakeLoaded(spec, device)
        made.append(ld)
        return ld
    return load


def test_plan_dedupes_shared_texts_and_orders_canary_tasks_first():
    runs = ["gtembert_base", "gtembert_base_ratio", "gtembert_base_autofj", "gtembert_base_k100", "mbert_base_autofj"]
    specs, items = J.plan(runs, ["Amphibian", "Galaxy"])
    assert [s.model for s in specs] == ["Alibaba-NLP/gte-modernbert-base", "nomic-ai/modernbert-embed-base"]
    gte = [i for i in items if i.spec == specs[0]]
    assert len(gte) == 4  # source and target per task; gte's reference-form source = its source texts
    assert sorted(gte[0].runs) == sorted(runs[:4])
    nomic = [i for i in items if i.spec == specs[1]]
    assert sorted(i.role for i in nomic if i.task == "Galaxy") == ["source", "source_ref", "target"]
    assert [i.task for i in items][:5] == ["Galaxy"] * 5 and items[0].canary and not items[-1].canary
    with pytest.raises(ValueError, match="not an embedding run"):
        J.plan(["fuzzy_nn"], TASKS)


def test_embed_job_encodes_resumes_and_runs_read_it(tmp_path, monkeypatch):
    store = str(tmp_path / "store")
    runs = ["gtembert_base", "gtembert_base_autofj", "egemma2_ctx_autofj", "mbert_base_ent"]
    made = []
    monkeypatch.setattr(J, "_run_checks", lambda ld: ({"model": ld.spec.model, "ok": True, "checks": []},
                                                     {"card": np.eye(2, dtype=np.float32)}))
    s = J.run_embed(runs, TASKS, store, device="cpu", loader=_fake_loader(made), log_path=str(tmp_path / "p.jsonl"),
                    echo=None)
    assert s["failed"] == [] and s["done"] == s["entries"] > 0 and set(s["checks"].values()) == {True}
    # one tokenizer thread per model, never the main thread
    assert all(ld.tok_threads and "MainThread" not in ld.tok_threads for ld in made)
    log = [json.loads(x) for x in open(tmp_path / "p.jsonl")]
    enc = [x for x in log if x["event"] == "encoded"]
    first_other = next(i for i, x in enumerate(enc) if x["task"] != "Galaxy")
    assert all(x["task"] == "Galaxy" for x in enc[:first_other])  # canary entries first
    assert J.check_store(store, runs, TASKS)["complete"]
    assert not J.check_store(store, runs + ["harrier_270m"], TASKS)["complete"]
    assert not J.check_store(store, runs, TASKS, dtype="float32")["complete"]  # dtype is part of every key
    assert os.listdir(os.path.join(store, "_checks"))
    # resume: everything complete, nothing encoded (models start loading before the plan, and are dropped)
    s2 = J.run_embed(runs, TASKS, store, device="cpu", loader=_fake_loader([]), echo=None)
    assert s2["encoded"] == s2["done"] == 0 and s2["skipped_complete"] == s["entries"]
    # a broken entry (right shape, bad values): the quick resume scan skips it, the full one re-encodes it
    it = J.plan(runs, TASKS)[1][0]
    np.save(embstore.paths(store, it.spec, it.key)[0], np.zeros((it.n_texts, 64), dtype=np.float32))
    assert J.check_store(store, runs, TASKS)["incomplete"][0]["state"].startswith("broken")
    s3 = J.run_embed(runs, TASKS, store, device="cpu", loader=_fake_loader([]), echo=None)
    assert s3["encoded"] == 0
    s3 = J.run_embed(runs, TASKS, store, device="cpu", loader=_fake_loader([]), echo=None, validate_existing=True)
    assert s3["done"] == 1 and J.check_store(store, runs, TASKS)["complete"]
    # a truncated array is caught by the quick scan too
    with open(embstore.paths(store, it.spec, it.key)[0], "r+b") as f:
        f.truncate(200)
    assert J.entry_state(store, it, quick=True).startswith("broken")
    assert J.run_embed(runs, TASKS, store, device="cpu", loader=_fake_loader([]), echo=None)["done"] == 1
    # the runs read the store: same matches and the same encoding cost as with the model in the process
    for run in runs:
        ld = FakeLoaded(registry.build(run, {"dtype": "bfloat16"}).encoder_spec(), "cpu")
        monkeypatch.setattr(E, "load_st", lambda spec, device, ld=ld: (ld, 0.0, 0.0))
        monkeypatch.setattr(E, "pick_device", lambda d="auto": "cpu")
        E.cache_clear()
        a = runner.run(run, TASKS, str(tmp_path / "out"), {"dtype": "bfloat16"}, run_name=run + "_inproc")
        b = runner.run(run, TASKS, str(tmp_path / "out"), {"dtype": "bfloat16", "store": store},
                       run_name=run + "_store")
        assert a["n_failed"] == b["n_failed"] == 0
        for t in TASKS:
            ma = runner.read_matches(str(tmp_path / "out" / (run + "_inproc") / t / "matches.jsonl"))
            mb = runner.read_matches(str(tmp_path / "out" / (run + "_store") / t / "matches.jsonl"))
            assert [(m.source, m.target, m.score, m.selected) for m in ma] == \
                   [(m.source, m.target, m.score, m.selected) for m in mb]
        ca, cb = a["cost"], b["cost"]
        assert ca["encode_flops_no_embed"] == cb["encode_flops_no_embed"]
        assert ca["encode_other_seconds"] == pytest.approx(cb["encode_other_seconds"])
        assert cb["from_store"] and cb["model_load_concurrent"]
        rj = json.load(open(tmp_path / "out" / (run + "_store") / "Galaxy" / "run.json"))
        assert rj["meta"]["from_store"] == store and rj["meta"]["cost"]["local_model_load_seconds"] == 0.0
        assert rj["meta"]["model_commit"] == "c" * 40 and "_commit" not in rj["meta"]["cost"]


def test_store_runs_fail_on_a_missing_entry(tmp_path):
    s = runner.run("gtembert_base", ["Galaxy"], str(tmp_path / "out"), {"dtype": "bfloat16", "store": str(tmp_path)})
    assert s["n_failed"] == 1
    rj = json.load(open(tmp_path / "out" / "gtembert_base" / "Galaxy" / "run.json"))
    assert "not in the store" in rj["error"]


def test_a_failing_entry_does_not_stop_the_job(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_run_checks", lambda ld: ({"ok": False, "checks": [{"name": "card", "ok": False}]}, {}))

    def load(spec, device):
        return FakeLoaded(spec, device, limit=40)  # the context texts are longer: their entries fail

    s = J.run_embed(["gtembert_base", "gtembert_base_ctx"], ["Galaxy"], str(tmp_path), device="cpu", loader=load,
                    echo=None)
    assert s["done"] == 2 and len(s["failed"]) == 2 and "never cut" in s["failed"][0]["error"]
    assert s["checks"] == {"Alibaba-NLP/gte-modernbert-base": False}


def test_a_failing_load_fails_only_that_model(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_run_checks", lambda ld: ({"ok": True, "checks": []}, {}))

    def load(spec, device):
        if "nomic" in spec.model:
            raise OSError("no such file")
        return FakeLoaded(spec, device)

    s = J.run_embed(["gtembert_base", "mbert_base"], ["Galaxy"], str(tmp_path), device="cpu", loader=load, echo=None)
    assert s["done"] == 2 and len(s["failed"]) == 2 and {f["error"] for f in s["failed"]} == {"load failed"}


def test_encoding_totals_from_the_store_and_in_process():
    gpu = {"local_model": "m", "local_model_seconds": 2.0, "device": "cuda:0", "gpu_name": "NVIDIA B200",
           "local_model_flops_no_embed": 10, "store_model_load_seconds": 30.0, "store_model_load_concurrent": True,
           "from_store": True}
    cpu = {"local_model": "m", "local_model_seconds": 5.0, "device": "cpu", "local_model_flops_no_embed": 4,
           "model_first_load_seconds": 3.0}
    t = costmod.encoding_totals({"a": {"method": gpu}, "b": {"method": dict(gpu)}})
    assert t["encode_gpu_seconds"] == 4.0 and t["encode_flops_no_embed"] == 20 and t["model_load_seconds"] == 30.0
    assert t["model_load_concurrent"] and t["encode_gpu_names"] == ["NVIDIA B200"] and t["from_store"]
    t = costmod.encoding_totals({"a": {"method": cpu}})
    assert t["encode_gpu_seconds"] is None and t["encode_other_seconds"] == 5.0 and not t["model_load_concurrent"]


def test_read_runs(tmp_path):
    f = tmp_path / "runs.txt"
    f.write_text("# models smallest first\ngtembert_base gtembert_base_ratio\n\nmbert_base  # nomic\ngtembert_base\n")
    assert J.read_runs([f"@{f}", "a,b", "a c"]) == ["gtembert_base", "gtembert_base_ratio", "mbert_base", "a", "b", "c"]


def test_cli_embed_requires_a_gpu_unless_allowed(tmp_path):
    from semjoin import cli

    assert cli.main(["embed", "--runs", "gtembert_base", "--tasks", "Galaxy", "--store", str(tmp_path),
                     "--device", "cpu"]) == 2
    assert cli.main(["embed", "--runs", "gtembert_base", "--tasks", "Galaxy", "--check-only", "--store",
                     str(tmp_path)]) == 1


def test_finished_models_are_freed(tmp_path, monkeypatch):
    import gc
    import weakref

    monkeypatch.setattr(J, "_run_checks", lambda ld: ({"ok": True, "checks": []}, {}))
    refs, released_alive = [], []
    log = []

    def load(spec, device):
        ld = FakeLoaded(spec, device)
        refs.append(weakref.ref(ld))
        return ld

    def echo(line):
        log.append(line)
        if " released " in line:
            gc.collect()
            released_alive.append(sum(r() is not None for r in refs))

    J.run_embed(["gtembert_base", "mbert_base"], ["Galaxy"], str(tmp_path), device="cpu", loader=load, echo=echo)
    assert released_alive == [1, 0]  # the first model is gone once released, while the second still works


def test_a_failed_load_is_retried_once(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_run_checks", lambda ld: ({"ok": True, "checks": []}, {}))
    calls = []

    def load(spec, device):
        calls.append(spec.model)
        if len(calls) == 1:
            raise ImportError("lazy import race")
        return FakeLoaded(spec, device)

    s = J.run_embed(["gtembert_base"], ["Galaxy"], str(tmp_path), device="cpu", loader=load, echo=None)
    assert len(calls) == 2 and s["done"] == 2 and s["failed"] == []


def test_store_write_failures_stop_the_job(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_run_checks", lambda ld: ({"ok": True, "checks": []}, {}))

    def bad_put(*a, **k):
        raise OSError("disk quota exceeded")

    monkeypatch.setattr(embstore, "put", bad_put)
    with pytest.raises(RuntimeError, match="store writes in a row failed"):
        J.run_embed(["gtembert_base", "gtembert_base_ctx", "mbert_base_ctx"], TASKS, str(tmp_path), device="cpu",
                    loader=lambda s, d: FakeLoaded(s, d), echo=None)


def test_st_source_drops_a_processor_class_the_repo_cannot_load(tmp_path, monkeypatch):
    import huggingface_hub

    snap = tmp_path / "snap" / "abc123"
    (snap / "1_Pooling").mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "gemma3_text"}')
    (snap / "tokenizer.json").write_text("{}")
    (snap / "tokenizer_config.json").write_text('{"processor_class": "Gemma3Processor", "eos_token": "<eos>"}')
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda model, f, revision=None: str(snap / f))
    src, note = ENC.st_source("org/m", "abc123", overlay_root=str(tmp_path / "ov"))
    assert src != "org/m" and "processor_class" in note
    assert json.load(open(os.path.join(src, "tokenizer_config.json"))) == {"eos_token": "<eos>"}
    assert sorted(os.listdir(src)) == ["1_Pooling", "config.json", "tokenizer.json", "tokenizer_config.json"]
    assert os.path.realpath(os.path.join(src, "tokenizer.json")) == os.path.realpath(snap / "tokenizer.json")
    assert ENC.st_source("org/m", "abc123", overlay_root=str(tmp_path / "ov"))[0] == src  # rebuilt in place
    # a repo that ships its processor files, or names no processor: loaded as it is
    (snap / "preprocessor_config.json").write_text("{}")
    assert ENC.st_source("org/m", "abc123") == ("org/m", None)
    (snap / "preprocessor_config.json").unlink()
    (snap / "tokenizer_config.json").write_text('{"eos_token": "<eos>"}')
    assert ENC.st_source("org/m", "abc123") == ("org/m", None)


# ---- loads and the process-wide default dtype (job 25852099) ----------------------------------------------------------
def test_check_param_dtypes_rejects_a_mixed_model():
    torch = pytest.importorskip("torch")
    ok = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.LayerNorm(2)).to(torch.bfloat16)
    ENC.check_param_dtypes(ok, "bfloat16")
    mixed = torch.nn.Sequential(torch.nn.Linear(2, 2).to(torch.bfloat16), torch.nn.Linear(2, 2))
    with pytest.raises(RuntimeError, match="not all bfloat16"):
        ENC.check_param_dtypes(mixed, "bfloat16")


def test_encoding_refuses_a_changed_default_dtype():
    torch = pytest.importorskip("torch")
    fwd = lambda inp, att: torch.ones(inp.shape[0], 3)  # noqa: E731
    torch.set_default_dtype(torch.bfloat16)
    try:
        with pytest.raises(RuntimeError, match="default dtype"):
            ENC.run_batches([[1, 2], [3]], pad_id=0, device="cpu", forward=fwd, max_batch_tokens=64,
                            max_batch_size=8)
    finally:
        torch.set_default_dtype(torch.float32)
    out, st = ENC.run_batches([[1, 2], [3]], pad_id=0, device="cpu", forward=fwd, max_batch_tokens=64,
                              max_batch_size=8)
    assert out.shape == (2, 3)


def test_a_forward_pass_waits_for_a_load():
    torch = pytest.importorskip("torch")
    seen = []
    fwd = lambda inp, att: (seen.append(torch.get_default_dtype()), torch.ones(inp.shape[0], 3))[1]  # noqa: E731
    started, release = threading.Event(), threading.Event()

    def fake_load():  # what from_pretrained does, holding the lock as the encoders' loads do
        with ENC.MODEL_LOCK:
            torch.set_default_dtype(torch.bfloat16)
            started.set()
            release.wait(5)
            torch.set_default_dtype(torch.float32)

    t = threading.Thread(target=fake_load)
    t.start()
    started.wait(5)
    r = threading.Thread(target=lambda: ENC.run_batches([[1]], pad_id=0, device="cpu", forward=fwd,
                                                        max_batch_tokens=64, max_batch_size=8))
    r.start()
    r.join(0.3)
    assert r.is_alive() and not seen  # blocked behind the load
    release.set()
    t.join()
    r.join(5)
    assert seen == [torch.float32]


def test_prefetch_reads_the_weight_files(tmp_path, monkeypatch):
    f = tmp_path / "model.safetensors"
    f.write_bytes(b"x" * 1000)
    monkeypatch.setattr(ENC, "weight_files", lambda m, r=None: [str(f)])
    assert ENC.prefetch("any", chunk=64) == pytest.approx(1e-6)


@pytest.mark.slow
def test_real_parallel_loads_give_uniform_bf16_models():
    """Loads in threads (as the GPU job's loader and job A's checks do) on cached small models: every parameter bf16
    and the process default back at float32. Before MODEL_LOCK this failed on most tries (mixed float32 layers)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    from concurrent.futures import ThreadPoolExecutor

    names = ["gtembert_base", "harrier_270m", "egemma2", "mbert_large", "qwen3emb_0.6b"]
    specs = J.run_specs(names, "bfloat16")
    if any(ENC.resolve_commit(s.model, s.revision) is None for s in specs):
        pytest.skip("models not cached")
    ENC.import_all()
    for s in specs:
        ENC.warm_up(s)
    with ThreadPoolExecutor(len(specs)) as ex:
        lds = list(ex.map(lambda s: ENC.load(s, "cpu"), specs))
    for ld in lds:
        mdl = ld.obj[1] if ld.spec.backend == "qwen3" else ld.obj
        assert {p.dtype for p in mdl.parameters()} == {torch.bfloat16}, ld.spec.model
    assert torch.get_default_dtype() == torch.float32
