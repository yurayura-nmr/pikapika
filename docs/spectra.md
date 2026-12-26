# Starting from spectra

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
