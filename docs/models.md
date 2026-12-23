# Model definitions

These are the equations the program computes.

Notation: $\nu_{\mathrm{CPMG}}$ effective CPMG frequency (Hz); $R_{2,\mathrm{eff}}$ effective
transverse relaxation rate (s$^{-1}$); $k_{ex}=k_{AB}+k_{BA}$; $p_A+p_B=1$; $\Delta\omega$ in rad/s;
$R_{20}$ intrinsic rate in absence of exchange. $\Delta\omega$ scales with field:
$\Delta\omega_{B_0}=\Delta\omega_{\mathrm{base}}\cdot B_0/B_{0,\mathrm{base}}$.

Conventions:

- The first `DATA` column is $1/\tau_{cp} = 2\,\nu_{\mathrm{CPMG}}$, **not** $\nu_{\mathrm{CPMG}}$.
- The population parameter of `CPMG_RICHARDS` is $p_Ap_B$ ($p_A \ge p_B$).
- The sign of $\Delta\omega$ does not affect the two-site result.
- The order of the `CPMG_MEIBOOM` parameters differs between input files: they are matched by name.

| Model (`FUNCTION`) | Parameters |
|---|---|
| `CPMG_CONST` | R20 |
| `CPMG_MEIBOOM` | kex, pdw = papb·dw², R20 |
| `CPMG_RICHARDS` | dw, kex, papb, R20 |

## Search
The `METHOD` lines of an input file are ignored. Each group of coupled data sets gets random starts, the best are run
to convergence, and the best solution is then kicked at three scales until several kicks in a row find nothing lower.

The search adapts to the data: it begins with 10 starts, and if all 3 refined ones end at the same chi2 it stops
adding starts and needs only 2 misses in a row. Otherwise, or if a kick then finds something lower, it does the full
search (30 starts, 8 refined, 5 misses). `fit(..., adaptive=False)` always does the full search. Agreement is strong
evidence, not proof, that the lowest minimum was found; on rugged problems even the full search can end at
different chi2 for different seeds.

## No exchange (`CPMG_CONST`)

$$R_{2,\mathrm{eff}}(\nu_{\mathrm{CPMG}}) = R_{20}$$

Null model for model comparison (AIC/BIC).

## Fast exchange, Luz-Meiboom (`CPMG_MEIBOOM`)

Valid for $k_{ex} \gg \Delta\omega$.

$$R_{2,\mathrm{eff}} = R_{20} + \frac{\phi_{ex}}{k_{ex}}\left[1-\frac{4\nu_{\mathrm{CPMG}}}{k_{ex}}\tanh\!\left(\frac{k_{ex}}{4\nu_{\mathrm{CPMG}}}\right)\right],
\qquad \phi_{ex}=p_Ap_B\,\Delta\omega^2$$

Parameters: $k_{ex}$, $p_Ap_B\Delta\omega^2$ (rad$^2$/s$^2$), $R_{20}$. Reference: Luz & Meiboom,
J. Chem. Phys. 39, 366 (1963).

$p_A$ and $\Delta\omega$ appear only as the product $\phi_{ex}$, so this model cannot separate them.
At several fields $\phi_{ex}$ scales with $B_0^2$, which does not separate them either.

## Two-site exchange, Carver-Richards (`CPMG_RICHARDS`)

Assuming $R_{2A}=R_{2B}=R_{20}$:

$$R_{2,\mathrm{eff}} = R_{20} + \frac{k_{ex}}{2} - \nu_{\mathrm{CPMG}}\,\cosh^{-1}\!\Big(D_+\cosh\eta_+ - D_-\cos\eta_-\Big)$$

$$\psi = k_{ex}^2-\Delta\omega^2,\quad \zeta = 2\,\Delta\omega\,k_{ex}\,(p_B-p_A),\quad N=\sqrt{\psi^2+\zeta^2}$$

$$D_\pm = \tfrac12\left(\pm1 + \frac{k_{ex}^2+\Delta\omega^2}{N}\right),\qquad
\eta_\pm = \frac{\tau}{\sqrt2}\sqrt{\pm\psi+N}$$

where $\tau = \tau_{cp} = 1/(2\,\nu_{\mathrm{CPMG}})$. With $p_A-p_B=\sqrt{1-4\,p_Ap_B}$ this is parameterized by
$(\Delta\omega, k_{ex}, p_Ap_B, R_{20})$.

Numerics: of $N+\psi$ and $N-\psi$, the smaller is computed as $\zeta^2$ divided by the larger, because
subtracting two nearly equal numbers loses precision. When $\cosh\eta_+$ would overflow, use the asymptotic form
$\cosh^{-1}(x)\approx \eta_+ + \ln D_+$ (the $D_-\cos\eta_-$ term is negligible).
Reference: Carver & Richards, J. Magn. Reson. 6, 89 (1972); see also Millet et al.,
JACS 122, 2867 (2000).

## Simple curves (`CONST`, `LINEAR`, `PARABOLA`, `EXP2`, `EXP3`, `GAUSS`, `GAUSS2`)

One variable $x$, data lines `DATA x y err`, no $R_{20}$.

| Function | Curve |
|---|---|
| `CONST` | $C$ |
| `LINEAR` | $A + Bx$ |
| `PARABOLA` | $A + Bx + Cx^2$ (give $x$ relative to a reference, for example $T - 298$ K: $A$ is then the value there, $B$ the slope there, $2C$ the curvature) |
| `EXP2` | $A e^{Bx}$ (a decay has $B<0$: the rate is $-B$) |
| `EXP3` | $A e^{Bx} + C$ |
| `GAUSS` | $A e^{-Bx^2}$ |
| `GAUSS2` | $A e^{-Bx^2} + C e^{-Dx^2}$ |

## Titrations
`b0` total ligand, `a0` total protein. `DATA b0 a0 [nucleus field index] y`, with no error column: the fit is
unweighted, chi2 is the plain sum of squares, and Monte Carlo errors take the noise from the residuals.

`FUNCTION TITR_classic2`, fast exchange: `y = dd * fb` with parameters `Kd` (M), `N` and one shift change `dd` (ppm)
per nucleus. `fb` is the fraction of protein bound to a ligand that has `N` sites per protein:
`fb = (z - sqrt(z^2 - 4 N b0/a0)) / 2`, `z = Kd/a0 + N b0/a0 + 1`. The number of sites may be written `bmol`.
With an error column the fit is weighted.

In fast exchange the curve is proportional to each `dd`, so `dd` is not searched: for every trial `Kd` and `N` the best
value follows directly (weighted linear least squares, kept inside its range), a method called variable projection.

## CLEANEX
`FUNCTION CLEANEX`, `DATA tm y err`, or `DATA tm x index y err` (`x` and `index` are not used): `y = k / (R1a - R1b + k) * (exp(-R1b tm) - exp(-(R1a + k) tm))`.
When `k < R1b`, `(k, R1b - k, R1a + k)` gives the same curve, so the data cannot choose between the two.

## R1rho (two states)
`dw` rad/s at the base field, `kex` 1/s, offsets and spin-lock strengths in Hz. `R20` (and `R1` off resonance) is one
per field, named by the first index digit.

| FUNCTION | DATA columns |
|---|---|
| `R1RHO_PALMER05_ON`, `R1RHO_MATRIX_ON` | `w1 offset temperature field tau index y err` (`offset` not used) |
| `R1RHO_PALMER05_OFF`, `R1RHO_MATRIX_OFF` | the same, with `offset` used |

`field` is the ratio to the base field. `R20` and `R1` may carry a second index digit (`R20_0_0`); one value per data
set. `PALMER05` is the expression of Miloushev and Palmer (J. Magn. Reson. 177, 221, 2005); `MATRIX` propagates the 6x6
Bloch-McConnell matrix and takes `-ln(spin-locked fraction)/tau`. In `PALMER05_OFF` the offset is that of the
spin-lock carrier from the resonance of state A.

## DATA lines and errors
Except for CPMG a line is `x... [index] y [err]`. Without errors the fit is unweighted, chi2 is the sum of squares,
and Monte Carlo takes the noise from the residuals.
