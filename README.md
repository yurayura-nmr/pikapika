# pika² (pronounced "pikapika")

Fitting of NMR relaxation dispersion (CPMG, R1rho) and related curves on your own computer: from the command line, a web
page, or an AI agent. Early development.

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

**Every later session:** open the terminal and run `conda activate pikapika` first. If the prompt starts with
`(pikapika)`, you are in the right environment. Commands such as `pikapika fit pika.in` work from any folder; give the
path to your file, for example `pikapika fit C:\data\run1\pika.in`.

**Update to the newest version** (new features and fixes appear here often; close the web page first). This is for an
existing installation; on a new environment use step 3 instead:

```
conda activate pikapika
pip install --upgrade --force-reinstall --no-deps "pikapika @ git+https://github.com/yurayura-nmr/pikapika"
```

Then start `pikapika ui` again. Your own files and results are not touched.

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

## A first analysis in the web page, step by step

Start the page with `pikapika ui` (after `conda activate pikapika`). It opens in your browser and runs on your own computer
only. The first two steps use `examples/p62_CPMG_residue_by_residue.in` (CPMG data, published; see `examples/README.md`),
so you can follow along before using your own data. The pictures were taken with this file and, for the spectra, with
made-up planes.

**1. Choose the input file.** "Choose File" under "If you have an input file". pikapika reads the model from the file
(here Carver-Richards CPMG), lists the residues, and you can untick residues you want to leave out.

![Step 1: choose the input file](docs/img/walk-1-choose-input.png)

**2. Fit.** Press "Fit". The defaults (30 random starts, no Monte Carlo) are a sensible first try; a large fit takes
seconds to a few minutes.

![Step 2: fit](docs/img/walk-2-fit.png)

**3. Look at the result.** The boxes give the total χ², the degrees of freedom and the reduced χ². Yellow notes warn when
a parameter sits at its limit or the model does not explain the data. Click a residue in the table to see its data,
the curve and the residuals. "Download table (CSV)", the PDF plots and the JSON result are above the table.

![Step 3: results](docs/img/walk-3-results.png)

**4. Choose what is shared (optional).** "Sharing of parameters" decides which residues have their own value of a
parameter (local), share one value (global or a group letter), keep a fixed number, or must stay inside a range
(restrained). Fit again to compare; the `compare` tool of the agent interface or `pikapika.api.compare` gives an
F-test and AIC for two fits of the same data.

![Step 4: sharing of parameters](docs/img/walk-4-sharing.png)

**5. Planes and peaks (optional).** If you have the planes (NMRView `.nv`), step 3 of the page shows the peak behind
every data point, or makes the input for you. Choose the planes, tell the table which plane is the reference (T = 0) and
the delays and 1/tcp of the others. A peak list is optional: without one, "Show the picks in the reference plane" draws the
reference plane with a + on every pick (the threshold can be changed, and the list downloaded), and "Measure peaks and make
an input" uses these picks. The peaks are unassigned (`?001`, `?002`, ...) and the picking is rough: look at it.

![Step 5: planes, picks and the input from them](docs/img/walk-5-planes-and-picks.png)

**6. Hover a data point.** With the planes loaded, hovering a point of the fit shows the spectrum it came from, with
the measured plane on the left and the reference plane on the right. `+` and `-` move the lowest contour; clicking in
the left plot measures that point at another position (for an input made from the planes in the page, "use this value"
replaces the point and fits again).

![Step 6: the peak behind a data point](docs/img/walk-6-hover-spectrum.png)

**7. Show the dispersion on a structure (optional, CPMG).** Below the results, "Colour a structure by a fitted value" takes a
PDB file and gives a zip with the structure (the value of each residue in the B-factor column) and scripts for PyMOL and
ChimeraX. By default the value is *R*<sub>ex</sub> of the fitted curve (see "Colour a structure by *R*<sub>ex</sub>" below).

![Step 7: colour a structure by Rex](docs/img/walk-8-structure.png)

**Look at it in the page (optional).** "Show in 3D" draws the same colouring in the page: rotate with the mouse, zoom with the
wheel, hover a residue for its value, and click a coloured residue to open its dispersion curve (the residue of the data set
that is open in the table is marked in black). This needs a viewer that is not part of pikapika: the first time, the page asks
before it downloads one file (NGL, MIT licence, 1.3 MB, from the jsDelivr CDN, checked against a fixed SHA-256); after that it
works offline. Nothing about your data is sent. `pikapika viewer` says whether it is installed and where the file goes, and
`pikapika viewer --install` downloads it from the command line. On a computer without internet, put NGL 2.5.0
(`https://cdn.jsdelivr.net/npm/ngl@2.5.0/dist/ngl.js`) at the path that `pikapika viewer` shows, or name it in the environment
variable `PIKAPIKA_NGL`.

![The 3D view: Rex of the fitted curve for the cyclic diubiquitin example data, shown on ubiquitin (PDB 1UBQ)](docs/img/walk-9-viewer.png)

**Other series, for example temperature.** A series against temperature (linear or parabola) is fitted in the same
page with `FUNCTION LINEAR` or `PARABOLA` (see below). This is the same page after fitting three residues:

![A parabola fitted to shifts against temperature](docs/img/walk-7-temperature-parabola.png)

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
- curves: `CONST`, `LINEAR`, `PARABOLA`, `EXP2`, `EXP3`, `GAUSS`, `GAUSS2`

A series against temperature (chemical shifts, intensities) is a `LINEAR` or `PARABOLA` curve with one data set per
residue: write the temperature relative to a reference, for example `T - 298` in K, so that `A` is the value at 298 K,
`B` the slope there and `2C` the curvature. Leave out the error column for an unweighted fit.

```
FUNCTION PARABOLA
SET 5-HN
PAR A -50 50
PAR B -1 1
PAR C -0.1 0.1
DATA -20 8.3801 0.002      # x (T - 298), y, error
DATA -10 8.2900 0.002
DATA   0 8.1980 0.002
DATA  10 8.1155 0.002
```

Fit it with `LINEAR` as well and compare the two (MCP tool `compare`, or `pikapika.api.compare`): an F-test and AIC say
whether the curvature is justified.

`--model` fits two-state CPMG data with another of the CPMG models, and `--exclude 7-HN,60-HN` leaves residues out.
The web page does both too, and lets you choose which residues share a parameter.

In the web page, "Sharing of parameters" sets each parameter of each residue from a menu:

- **local**: the residue has its own value. **global** or **A, B, C ...**: residues share one value (all global ones
  one together, each letter its own group).
- **fixed**: the residue keeps the number you type in the box next to the menu, and the parameter is not fitted. For
  example, fixing R<sub>1,B</sub> at 0 in CLEANEX-PM simplifies the equation and needs fewer data points.
- **restrained**: the residue has its own value, and the fit must stay between the low and the high box. Without it, the
  range in the input file only says where the random starts begin. The range of a global or group value is set in
  "Limits of a shared parameter" under the menus.

Click residue names to select several, then use the top row to set them all at once (with none selected, it sets all
residues). The page writes these choices back as `PAR`, `FIXED`, `REST` and `GPAR` lines when you download the input
file. When the fit reports a parameter "at its limit", fixing or restraining it is often the next step.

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

For CLEANEX-PM there are two ways, and both stay available:

- **Intensities from another program** (for example PINT): make the input file from them as in `examples/`, open it in
  the web page, then open "Spectra" (step 3). Choose the planes (`.nv`) and the peak list (`.xpk`), type the mixing time
  of each plane in the table (0 for the reference) or paste a column of times, and press "Show the spectrum when I
  hover a point". The page tells you which residues found a peak. A data point is matched to its spectrum by residue
  name and mixing time. The peak list labels may be the residue name or just the residue number.
- **From the planes themselves**: fill the same table without an input file and press "Measure peaks and make an
  input". The data are I / I0 with I0 the mean of the reference planes (mixing time 0), and the errors come from mixing
  times recorded twice (or from empty boxes, `--noise`). The input is fitted and the spectra are shown on hover.

**Measuring one point again.** In the spectrum panel that opens when you point at a data point, click another position
in the left plot (it is marked with a cross). pika² sums the same box there and shows the new intensity and data value
next to the old ones. If the input was made from the planes in the page, "use this value" replaces that point (that
residue in that plane only): the input is made again, with a comment line `# re-picked: ...` that records the position,
and fitted again. For an input file made with another program the new value is only shown for comparison.

On the command line, the planes are listed in `list.in` as `MIXING cleanex_1.nv 0.0251` lines (a plane with 0 is the
reference); `pikapika extract list.in -o pika.in` makes the input (and notes in its first line where the planes are) and `pikapika ui pika.in` opens it with the spectra, so that hovering a point shows its peak. `pikapika ui --spectra folder` names the spectra yourself.

No peak list yet? `PEAKLIST auto` in `list.in` (or `PEAKLIST auto 5` for a lower threshold, in units of the noise) picks the
first reference plane (T = 0) with a plain rule: positive points above sigma x noise that are the highest of their 3 x 3
neighbours. The peaks are unassigned, named `?001`, `?002`, ... from the strongest, and kept next to the input file
(`pika_<plane>_picked.xpk`) so that you can look at them and correct them. This is a rough first check, not a replacement
for a peak list you have looked at. `pikapika pick plane.nv -o peaks.xpk` writes such a list on its own.
In the web page (step 3), leave the peak list empty and choose the planes: "Show the picks in the reference plane" draws the
reference plane with a + on every pick (the threshold can be changed, the list can be downloaded), and "Measure peaks
and make an input" then uses these picks.
The page can also read such a file ("CPMG with two fields, noise boxes, or a ready list.in?").

## Colour a structure by *R*<sub>ex</sub>

If you have a structure (PDB file), pikapika can show where the dispersion is. *R*<sub>ex</sub> is taken from the *fitted* curve (the
model *R*<sub>2,eff</sub> at the lowest minus the highest CPMG frequency of the residue's data, in one field; the highest field unless
`--field` says otherwise), which is less noisy than the difference of two measured points. A residue whose fit is not clearly
better than a flat line (F-test, p > 0.01; change it with `--alpha`) gets no value, so noise does not colour the structure.

```
pikapika structure pika.in structure.pdb -o rex
```

This fits the input (or reads a fit saved with `fit --json` and `--result`) and writes `rex.pdb` (the value of each residue in
the B-factor column, 0 = no value), `rex.pml` (PyMOL), `rex.cxc` (ChimeraX) and `rex.csv`. Open the `.pml` in PyMOL or the `.cxc`
in ChimeraX with the `.pdb` in the same folder. Residues are matched by the number at the start of the data set name (`408-HN`
is residue 408); `--offset N` shifts the numbers, `--chains A` colours only some chains, and `--quantity KEX` (or `DW`, `PAPB`)
colours by a fitted parameter instead. `--max` sets the top of the colour scale (so that one large value does not make all the
others look alike) and `--min` hides residues below a value and sets the bottom of the scale; both are boxes in the web page and
arguments of the agent tool (`max_value`, `min_value`). A data set whose name holds several residues (an overlapped peak such
as `A116+I218`) gets no value, since the dispersion cannot be assigned to one of them; the list of residues without a value
says so. The command lists the residues that got no value and the data sets whose residue is not
in the structure. In the web page, the same is under "Colour a structure by a fitted value" below the results (step 7 above);
the agent tool is `map_structure`. Open the files in a viewer you already use (PyMOL, ChimeraX); the scripts colour residues with
a value from yellow (0) to red (the largest value, or `--max`) and the others grey.

## Agent tools (MCP)

```
claude mcp add pikapika -- pikapika mcp
```

The tools are `list_models`, `inspect_input`, `get_sharing`, `fit`, `compare`, `map_structure` (*R*<sub>ex</sub> on a structure), `get_set` and `plot`. `fit` can also change the model and the sharing
(local, global, groups, fixed values, ranges), and `compare` weighs two saved fits against each other (AIC, BIC, F-test). They read and write files on your machine,
and what they return goes to the model the agent uses: consider that before using unpublished data.

## Development

`pip install -e .[dev,fast,plot]`, then `pytest`.

## License

MIT (see `LICENSE`).
