# pika² (pronounced "pikapika")

Fitting of NMR relaxation dispersion (CPMG, R<sub>1ρ</sub>) and related curves on your own computer: from the command line, a web
page, or an AI agent (MCP). Early development.

- **Models:** two-state CPMG (Carver-Richards, Luz-Meiboom), R<sub>1ρ</sub>, CLEANEX-PM, titration, and simple curves
  (exponentials, Gaussians, line, parabola for series against temperature). Equations: [docs/models.md](docs/models.md).
- **Input:** the plain-text input files of GLOVE-style programs, or the spectra (NMRView) and a peak list; without a peak list
  pikapika can pick a rough first one.
- **Web page** (`pikapika ui`): fit, choose which residues share parameters, look at the peak behind every data point,
  colour a structure by *R*<sub>ex</sub>, optionally in 3D.
- **Agent tools:** an MCP server, so that an AI agent can inspect, fit, compare and plot.

## Install

You type a few commands in a terminal; nothing is installed system-wide, and removing it later is one command.
(Windows: open "Anaconda Prompt" or "Miniforge Prompt" from the Start menu. Mac and Linux: open "Terminal".)

**1. Get conda** (once). If `conda --version` already prints a number, skip this. Otherwise install
[Miniforge](https://github.com/conda-forge/miniforge) or Miniconda and reopen the terminal. Conda gives pikapika its own
Python, so it cannot disturb other programs on your computer.

**2. Make a separate environment** (once). It brings Python 3.12, git and numba (the compiled kernels; conda has ready-made
versions for every system, while pip sometimes has to build them and fails):

```
conda create -n pikapika --override-channels -c conda-forge python=3.12 pip git numba
```

Answer `y` when asked. Here `pikapika` is only the name of the environment.

**3. Switch to it and install** (the second command downloads pikapika from GitHub and takes a minute or two):

```
conda activate pikapika
pip install "pikapika[fast,plot] @ git+https://github.com/yurayura-nmr/pikapika"
```

`fast` is the compiled kernels (Numba) that make large fits several times quicker; it is already in the environment from
step 2. `plot` adds the plots (Matplotlib).

**4. Check that it works:**

```
pikapika --help
pikapika ui
```

The second command opens the web page in your browser. It runs on your own computer only. Close it with Ctrl+C in the
terminal.

Problems, or more detail (every later session, removing it, error messages): [docs/install.md](docs/install.md).

**Update to the newest version** (new features and fixes appear here often; close the web page first). This is for an
existing installation; on a new environment use step 3 instead:

```
conda activate pikapika
pip install --upgrade --force-reinstall --no-deps "pikapika @ git+https://github.com/yurayura-nmr/pikapika"
```

Then start `pikapika ui` again. Your own files and results are not touched.

## Quick start

```
pikapika ui                                    # web page: choose a file, fit, look at the plots
pikapika fit pika.in                           # command line: best parameters and chi2
```

The [examples folder](https://github.com/yurayura-nmr/pikapika/tree/main/examples) has ten input files from the authors'
published work (the table is in [examples/README.md](examples/README.md)); download one to try the commands above.

## Documentation

| | |
|---|---|
| [A first analysis in the web page](docs/walkthrough.md) | step by step, with pictures |
| [Fitting, models and input files](docs/input-files.md) | commands, the model list, sharing of parameters, series against temperature |
| [Starting from spectra](docs/spectra.md) | planes and peak lists, the peak picker, CLEANEX-PM, measuring a point again |
| [*R*<sub>ex</sub> on a structure](docs/structure.md) | PyMOL and ChimeraX files, the optional 3D view |
| [Agent tools (MCP)](docs/agent-tools.md) | what an AI agent can do with pikapika |
| [Model equations](docs/models.md) | the formulas |
| [Installing, troubleshooting](docs/install.md) | |
| [Development](docs/development.md) | tests, CI, contributing |

## License

MIT (see `LICENSE`).
