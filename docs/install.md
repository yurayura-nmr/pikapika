# Installing pikapika

The short version is in the [README](../README.md#install). This page has the rest.

**Every later session:** open the terminal and run `conda activate pikapika` first. If the prompt starts with
`(pikapika)`, you are in the right environment. Commands such as `pikapika fit pika.in` work from any folder; give the
path to your file, for example `pikapika fit C:\data\run1\pika.in`.

**Remove it:** `conda deactivate`, then `conda env remove -n pikapika`.

**If something goes wrong**

- `pikapika: command not found` or "not recognized": the environment is not active; run `conda activate pikapika`.
- `ModuleNotFoundError: No module named 'numpy'` (or `pydantic`, `scipy`) when starting: pikapika was installed with the
  update command, which leaves out the packages it needs. Run the install command of step 3.
- `Failed building wheel for llvmlite` (or numba), common on Intel Macs: pip tried to build Numba itself. Run
  `conda install -n pikapika -c conda-forge numba`, then the install command of step 3 again. If that is not possible,
  `pip install "pikapika[plot] @ git+https://github.com/yurayura-nmr/pikapika"` works without Numba; CPMG fits are then
  slower.
- `git` not found during installation: you skipped `git` in step 2; run `conda install -n pikapika -c conda-forge git`.
- Plain `pip install` outside an environment may fail with "externally managed environment" or put pikapika in the wrong
  Python; use the steps above.
- A browser tab that was open from an earlier session shows a message instead of the page: open the address printed in
  the terminal after "pikapika is at".

Already comfortable with Python environments? `pip install "pikapika[fast,plot] @ git+https://github.com/yurayura-nmr/pikapika"`
in any Python 3.12 or newer environment with git does the same.
