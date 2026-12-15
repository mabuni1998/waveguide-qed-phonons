# Waveguide QED with a phonon bath

Code and data for the paper

> M. Bundgaard-Nielsen, J. Iles-Smith, S. Hughes, *Exact quantum-pulse scattering and time-delayed feedback for quantum emitters with non-Markovian phonon baths*, [arXiv:2612.22697](https://arxiv.org/abs/2612.22697) (2026)

A two-level emitter couples to a waveguide and to a bath of acoustic phonons. Both are treated
numerically exactly with tensor networks:

- The waveguide is a density-matrix time-bin matrix product state (MPS), as in
  [QwaveMPS](https://github.com/SofiaArranzRegidor/QwaveMPS). It takes Fock-state input pulses, keeps the full
  output field, and can include a mirror with a time delay.
- The phonon bath is a uniform process tensor, computed with
  [uniTEMPO](https://github.com/val-link/iTEBD-TEMPO) by Valentin Link.
- The two are joined at the emitter: the open bond of the process tensor is an extra leg of the
  system bin in the MPS.

## Quick start

Python 3.10 or newer.

```
pip install -r requirements.txt
python fig4_subtraction.py
```

This scatters a two-photon pulse off the emitter for three pulse widths and prints the photon-number
distribution of the input-pulse mode. For `sigma = 1.2 tau_pi` the result is `1 - F = 0.01391`. The script takes
about 5 minutes and needs 3 GB of memory.

The parameters are at the top of each script. Change them there.

The code is usually fastest with one thread per run: set `OMP_NUM_THREADS=1` (or `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS`) and start several runs in parallel.

## Reproducing the figures

`python plot_figures.py` draws the data panels of Figs. 2 to 5 from the files in `data/`. Each point can be
recomputed with one of these scripts:

| Figure | Script | Data |
|---|---|---|
| 2, emission spectrum | `fig2_spectrum.py` | `spectrum.csv` |
| 3, mirror | `fig3_mirror.py` | `mirror_population.csv`, `mirror_indistinguishability.csv` |
| 4, photon subtraction | `fig4_subtraction.py` | `subtraction.csv` |
| 5, short pulses | `fig4_subtraction.py` with a larger `gamma` | `subtraction.csv` |

`subtraction.csv` has one row per run, with all parameters and the photon-number distribution. The optimal
pulse widths are found from these rows in `plot_figures.py`, with a parabola through the best width and its
two neighbors.

Cost of single runs on one core of an Intel Xeon Gold 6226R (2.9 GHz):

| Run | Time | Memory |
|---|---|---|
| `fig2_spectrum.py`, 4 K | 1 min | 2.3 GB |
| `fig3_mirror.py`, 4 K, `tau = 1` | 9 min | 0.8 GB |
| `fig3_mirror.py`, 20 K, `tau = 3` | 21 min | 1.1 GB |
| `fig4_subtraction.py`, exact, 4 K, N = 2, one width | 2 min | 3 GB |
| `fig4_subtraction.py`, exact, 4 K, N = 4, one width | 5 min | 16 GB |
| `fig4_subtraction.py`, exact, 4 K, N = 5, one width | 11 min | 42 GB |
| `fig4_subtraction.py`, exact, 4 K, N = 6, one width | 16 min | 64 GB |
| `fig4_subtraction.py`, ideal, N = 8, one width | 1 min | 6 GB |

## Files

| File | Content |
|---|---|
| `simulation_tn.py` | Time evolution: `t_evol_mar_tn` (vacuum or pulse input) and `t_evol_nmar_tn` (time-delayed feedback), and the block-wise SVD |
| `operators_dm.py` | Liouvillian, superoperators and density-matrix MPS helpers |
| `states.py` | Fock-state input pulse |
| `phonon_bath.py` | Spectral density, bath correlation function, process tensor |
| `photon_statistics.py` | First-order correlations, photon-number distribution of a temporal mode, indistinguishability |
| `iTEBD_TEMPO.py` | uniTEMPO by Valentin Link, see below |

`t_evol_mar_tn` and `t_evol_nmar_tn` are used like `t_evol_mar` and `t_evol_nmar` of QwaveMPS, with the same
input parameters and the same `Bins` as a result. The differences are that they take a Liouvillian and
density matrices, and the process tensor of the bath as an extra argument.

## Using it for something else

- *Another bath:* change `spectral_density` in `phonon_bath.py` and use a new `folder` in `process_tensor`. The
  memory time `n_c * delta` has to cover the decay of the bath correlation function, and the frequency grid
  the range of the spectral density. The process tensor takes about a minute to compute.
- *Another pulse:* pass any envelope, with one value per time bin, to `fock_pulse`.
- *Markovian decoherence:* add collapse operators to `liouvillian`.
- *Convergence:* vary `delta_t`, `d_t`, `bond_max` and `tol`, and check the trace error that the scripts print.
  `delta_t` must be a multiple of the time step of the process tensor (0.01 ps).

Units are ps and 1/ps with hbar = 1. The Hamiltonian contains the term R sigma^+ sigma^-, which cancels the
polaron shift -R, so the carrier is resonant with the zero-phonon line. The temperatures 4 K and 20 K of the
paper are k_B T / hbar = 0.53/ps and 2.65/ps.

## Credits and license

The waveguide part builds on [QwaveMPS](https://github.com/SofiaArranzRegidor/QwaveMPS), and `states.py` is
adapted from its development version. If you use the code, please cite the paper above and QwaveMPS
([Quantum 10, 2258 (2026)](https://doi.org/10.22331/q-2026-11-03-2258)). If you
use the process tensor, please also cite V. Link, H.-H. Tu and W. T. Strunz,
[Phys. Rev. Lett. 132, 200403 (2024)](https://doi.org/10.1103/PhysRevLett.132.200403).

`iTEBD_TEMPO.py` is the Python version of uniTEMPO. For new projects, its author recommends the newer Julia
package [UniformTEMPO.jl](https://github.com/uniformTEMPO/UniformTEMPO.jl).

License: GNU General Public License v3 (`LICENSE`), except `iTEBD_TEMPO.py`, which is under the Apache License
2.0 (`LICENSES/Apache-2.0-uniTEMPO.txt`).
