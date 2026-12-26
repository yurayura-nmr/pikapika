# A first analysis in the web page, step by step

Start the page with `pikapika ui` (after `conda activate pikapika`). It opens in your browser and runs on your own computer
only. The first two steps use `examples/p62_CPMG_residue_by_residue.in` (CPMG data, published; see [examples/README.md](../examples/README.md)),
so you can follow along before using your own data. The pictures were taken with this file and, for the spectra, with
made-up planes.

**1. Choose the input file.** "Choose File" under "If you have an input file". pikapika reads the model from the file
(here Carver-Richards CPMG), lists the residues, and you can untick residues you want to leave out.

![Step 1: choose the input file](img/walk-1-choose-input.png)

**2. Fit.** Press "Fit". The defaults (30 random starts, no Monte Carlo) are a sensible first try; a large fit takes
seconds to a few minutes.

![Step 2: fit](img/walk-2-fit.png)

**3. Look at the result.** The boxes give the total χ², the degrees of freedom and the reduced χ². Yellow notes warn when
a parameter sits at its limit or the model does not explain the data. Click a residue in the table to see its data,
the curve and the residuals. "Download table (CSV)", the PDF plots and the JSON result are above the table.

![Step 3: results](img/walk-3-results.png)

**4. Choose what is shared (optional).** "Sharing of parameters" decides which residues have their own value of a
parameter (local), share one value (global or a group letter), keep a fixed number, or must stay inside a range
(restrained). Fit again to compare; the `compare` tool of the agent interface or `pikapika.api.compare` gives an
F-test and AIC for two fits of the same data.

![Step 4: sharing of parameters](img/walk-4-sharing.png)

**5. Planes and peaks (optional).** If you have the planes (NMRView `.nv`), step 3 of the page shows the peak behind
every data point, or makes the input for you. Choose the planes, tell the table which plane is the reference (T = 0) and
the delays and 1/tcp of the others. A peak list is optional: without one, "Show the picks in the reference plane" draws the
reference plane with a + on every pick (the threshold can be changed, and the list downloaded), and "Measure peaks and make
an input" uses these picks. The peaks are unassigned (`?001`, `?002`, ...) and the picking is rough: look at it.

![Step 5: planes, picks and the input from them](img/walk-5-planes-and-picks.png)

**6. Hover a data point.** With the planes loaded, hovering a point of the fit shows the spectrum it came from, with
the measured plane on the left and the reference plane on the right. `+` and `-` move the lowest contour; clicking in
the left plot measures that point at another position (for an input made from the planes in the page, "use this value"
replaces the point and fits again).

![Step 6: the peak behind a data point](img/walk-6-hover-spectrum.png)

**7. Show the dispersion on a structure (optional, CPMG).** Below the results, "Colour a structure by a fitted value" takes a
PDB file and gives a zip with the structure (the value of each residue in the B-factor column) and scripts for PyMOL and
ChimeraX. By default the value is *R*<sub>ex</sub> of the fitted curve (details: [*R*<sub>ex</sub> on a structure](structure.md)).

![Step 7: colour a structure by Rex](img/walk-8-structure.png)

**Look at it in the page (optional).** "Show in 3D" draws the same colouring in the page: rotate, zoom, hover a residue for its
value, click a coloured residue to open its curve. The viewer is not part of pikapika; the page asks before it downloads it once
([details](structure.md#the-3d-view-optional)).

![The 3D view: Rex of the fitted curve for the cyclic diubiquitin example data, shown on ubiquitin (PDB 1UBQ)](img/walk-9-viewer.png)

**Other series, for example temperature.** A series against temperature (linear or parabola) is fitted in the same
page with `FUNCTION LINEAR` or `PARABOLA` (see [input-files.md](input-files.md)). This is the same page after fitting three residues:

![A parabola fitted to shifts against temperature](img/walk-7-temperature-parabola.png)
