# Development

```
pip install -e ".[dev,fast,plot]"
pytest
ruff check .
```

`fast` is Numba (the compiled kernels), `plot` is Matplotlib. Without Numba the kernels run as plain NumPy, which is slower and
can differ in the last digits; one example test therefore needs Numba to match its listed chi2.

Continuous integration (`.github/workflows/ci.yml`) runs `ruff` and `pytest` on Linux, Windows and macOS with Python 3.12, 3.14
and 3.15. A macOS job that stays queued or is cancelled is usually a shortage of runners on GitHub's side, not a failure of the
code; re-running it helps.

The optional 3D viewer (NGL) is not a dependency and not in the package: see [structure.md](structure.md#the-3d-view-optional)
and `src/pikapika/viewer.py`.
