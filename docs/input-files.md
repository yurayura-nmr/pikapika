# Fitting, models and input files

```
pikapika ui                                    # web page: choose a file, fit, look at the plots
pikapika fit pika.in                           # command line: best parameters and chi2
pikapika fit pika.in --mc 100 --jobs 6         # with Monte Carlo errors, on 6 processes
pikapika fit pika.in --plots fit.pdf --csv fit.csv
pikapika fit pika.in --figures figures.pdf     # figures for publication
```

The input is a plain text file (`pika.in`). The `examples` folder has ten of them from the authors' published work; see
[examples/README.md](../examples/README.md).

Models (equations in [models.md](models.md)):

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
