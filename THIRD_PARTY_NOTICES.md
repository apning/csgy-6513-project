# Third-party notices

This repository has no license of its own yet.

## Code included in this repository

### llmjoins (Immanuel Trummer)

`src/semjoin/methods/llm_join.py` is a port of code from https://github.com/itrummer/llmjoins
(`llmjoin/real/tuple_join.py`, `block_join.py`, `adaptive_join.py`, `llmjoin/common/tuning.py`), used under the
MIT License:

```
MIT License

Copyright (c) 2024 Immanuel

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`src/semjoin/methods/autojoin_driver/AjDriver.cs` is our own code; it calls the Auto-Join DLLs (below) the way their
demo program does, without copying it. `scripts/setup/dtt_convert.py`'s smoke test uses two example values from the
DTT authors' example script (load_model.py).

## Used but not included

These are installed or downloaded by `pyproject.toml` and `scripts/setup/`, and are not part of this repository.

| Tool | Used for | License |
|---|---|---|
| `autofj` 0.0.6 (PyPI) | the AutoFJ baseline (`methods/autofj.py` imports and subclasses it) | MIT (PyPI metadata) |
| AU-Join jar | the AU-Join baseline | MIT; downloaded by `scripts/setup/aujoin.sh` |
| Auto-Join DLLs | the Auto-Join baseline | Microsoft Research License: research use only. Downloaded by `scripts/setup/autojoin.sh`; never commit or redistribute them |
| DTT checkpoint and the authors' benchmark tables | the DTT baseline and its check | no license. Downloaded by `scripts/setup/dtt_checkpoint.sh`; not redistributed. `methods/dtt.py` is our own implementation, not the authors' code |
