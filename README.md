# pika² (pronounced "pikapika")

Fitting of NMR relaxation dispersion (CPMG, R1rho) and related curves on your own computer: from the command line, a web
page, or an AI agent. Early development.

## Install

```
pip install "pikapika[fast,plot] @ git+https://github.com/yurayura-nmr/pikapika"
```

This needs git and Python 3.12 or newer. `fast` adds compiled kernels (Numba), `plot` the plots (Matplotlib).

## Fit

```
pikapika ui                                    # web page: choose a file, fit, look at the plots
pikapika fit pika.in                           # command line: best parameters and chi2
pikapika fit pika.in --mc 100 --jobs 6         # with Monte Carlo errors, on 6 processes
pikapika fit pika.in --plots fit.pdf --csv fit.csv
pikapika fit pika.in --figures figures.pdf     # figures for publication
```

The input is a plain text file (`pika.in`). The `examples` folder has ten of them from the authors' published work; see
`examples/README.md`.

Models (equations in `docs/models.md`):

- CPMG: `CPMG_CONST`, `CPMG_MEIBOOM`, `CPMG_RICHARDS`
- R1rho: `R1RHO_PALMER05_ON`, `_OFF`, `R1RHO_MATRIX_ON`, `_OFF`
- exchange: `CLEANEX`
- titration: `TITR_classic2` (fast exchange)
- curves: `CONST`, `LINEAR`, `EXP2`, `EXP3`, `GAUSS`, `GAUSS2`

`--model` fits two-state CPMG data with another of the CPMG models, and `--exclude 7-HN,60-HN` leaves residues out.
The web page does both too, and lets you choose which residues share a parameter.

## Starting from spectra (CPMG)

Export the peaks picked in the reference spectrum as an NMRView list (`.xpk`; CcpNmr can also write this format), and
describe the planes (NMRView `.nv`) in a small file, `list.in`, in the same folder:

```
FIELD      70.957            # 15N frequency, MHz
BOXSIZE    1                 # summed box: 0 = 1x1, 1 = 3x3, 2 = 5x5 points
TOLERANCE  0 0               # Hz in 1H and 15N; above 0 the box follows the highest point
PEAKLIST   peaks.xpk

#          file        T (s)   1/tcp (1/s)
SPECTRUM   r2_1.nv     0       0           # reference (T = 0)
SPECTRUM   r2_2.nv     0.03    67
SPECTRUM   r2_3.nv     0.03    133
SPECTRUM   r2_4.nv     0.03    333
SPECTRUM   r2_5.nv     0.03    333         # recorded twice: used for the errors
```

```
pikapika extract list.in -o pika.in                      # one field
pikapika extract 700/list.in 950/list.in -o pika.in      # two fields
```

The web page can do the same from uploaded files. `pikapika ui --spectra path/to/spect` also shows the contours around
the peak behind each data point, which helps to judge outliers.

## Agent tools (MCP)

```
claude mcp add pikapika -- pikapika mcp
```

The tools are `list_models`, `inspect_input`, `fit`, `get_set` and `plot`. They read and write files on your machine,
and what they return goes to the model the agent uses: consider that before using unpublished data.

## Development

`pip install -e .[dev,fast,plot]`, then `pytest`.

## License

MIT (see `LICENSE`).
