# Colour a structure by *R*<sub>ex</sub>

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
in the structure. In the web page, the same is under "Colour a structure by a fitted value" below the results (step 7 of the [walkthrough](walkthrough.md));
the agent tool is `map_structure`. Open the files in a viewer you already use (PyMOL, ChimeraX); the scripts colour residues with
a value from yellow (0) to red (the largest value, or `--max`) and the others grey.

## The 3D view (optional)

"Show in 3D" draws the same colouring in the page: rotate with the mouse, zoom with the
wheel, hover a residue for its value, and click a coloured residue to open its dispersion curve (the residue of the data set
that is open in the table is marked in black). This needs a viewer that is not part of pikapika: the first time, the page asks
before it downloads one file (NGL, MIT licence, 1.3 MB, from the jsDelivr CDN, checked against a fixed SHA-256); after that it
works offline. Nothing about your data is sent. `pikapika viewer` says whether it is installed and where the file goes, and
`pikapika viewer --install` downloads it from the command line. On a computer without internet, put NGL 2.5.0
(`https://cdn.jsdelivr.net/npm/ngl@2.5.0/dist/ngl.js`) at the path that `pikapika viewer` shows, or name it in the environment
variable `PIKAPIKA_NGL`.

![The 3D view: *R*ex of the fitted curve for the cyclic diubiquitin example data, shown on ubiquitin (PDB 1UBQ)](img/walk-9-viewer.png)
