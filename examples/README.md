# Examples

Input files from published work of the authors, one per analysis, in the pikapika input format. pikapika ignores the
`METHOD` and plotting lines in them.

```
pikapika fit examples/cyclic_diUb_Luz-Meiboom.in
pikapika ui                                  # then choose the file on the page
```

| File | Model | Data sets / points | chi2 of the best fit | Data from |
|---|---|---|---|---|
| `ubiquitin_R2_decays.in` | EXP2 | 70 / 840 | 1164.5 | [1] |
| `p62_CPMG_residue_by_residue.in` | CPMG_RICHARDS | 24 / 384 | 2427.0 | [1] |
| `p62_CPMG_global.in` | CPMG_RICHARDS | 24 / 384 | 3526.0 | [1] |
| `asyn_CLEANEX-PM.in` | CLEANEX | 71 / 284 | 368.3 | [1] |
| `NBR1_titration.in` | TITR_classic2 | 59 / 798 | 884.0 | [2] |
| `cyclic_diUb_Luz-Meiboom.in` | CPMG_MEIBOOM | 11 / 374 | 7426.4 | [3] |
| `cyclic_diUb_Carver-Richards.in` | CPMG_RICHARDS | 11 / 374 | 5155.0 | [3] |
| `cyclic_diUb_Carver-Richards_Val70_separate.in` | CPMG_RICHARDS | 11 / 374 | 4723.9 | [3] |
| `ubiquitin_R1rho_each_residue.in` | R1RHO_MATRIX_ON | 4 / 76 | 51.83 | [4] |
| `ubiquitin_R1rho_shared_exchange.in` | R1RHO_MATRIX_ON | 4 / 76 | 55.12 | [4] |

- The two p62 files leave out the first point of each residue (1/tau_CP = 40 s^-1), an acquisition artefact; the
  alpha-synuclein file leaves out one noisy residue (136); `NBR1_titration.in` has four data sets switched off with
  `#SET`.
- In the Carver-Richards files `PAPB` is the product pA*pB of the two populations, not pB.
- The last file shares kex and pB between the four residues, the one before fits each residue on its own.
- The R1rho values are the points and error bars of Figure 5E in [4], read back from the published figure.
- For `p62_CPMG_global.in` pikapika reached the lowest chi2 (3526) in five of five runs.

[1] Nishizawa, M. et al. Effects of weak nonspecific interactions with ATP on proteins. J. Am. Chem. Soc. 143,
11982-11993 (2021).
[2] Walinda, E. et al. Solution structure of the ubiquitin-associated (UBA) domain of human autophagy receptor NBR1 and
its interaction with ubiquitin and polyubiquitin. J. Biol. Chem. 289, 13890-13902 (2014).
[3] Sorada, T. et al. An integrated approach of NMR experiments and MD simulations visualizes structural dynamics of a
cyclic multi-domain protein. Protein Sci. 32, e4768 (2023).
[4] Walinda, E. et al. F1F2-selective NMR spectroscopy. J. Biomol. NMR 68, 41-52 (2017).
