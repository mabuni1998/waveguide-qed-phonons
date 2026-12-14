"""
Figs. 4 and 5: photon subtraction. A Gaussian Fock pulse with N photons scatters off the emitter, and F is
the probability to find N - 1 photons in the mode of the input pulse afterwards.

The parameters of every run in the paper are listed in data/subtraction.csv.
"""
import numpy as np
import QwaveMPS as qmps

from operators_dm import convert_to_dm, liouvillian
from phonon_bath import Bath, process_tensor
from photon_statistics import mode_photon_distribution
from simulation_tn import t_evol_mar_tn
from states import fock_pulse

# ------------------ Parameters (ps and 1/ps) ------------------
model = "exact"          # "exact" phonon bath, "zpl-loss" or "ideal" (no phonons)
photon_num = 2           # number of photons N in the pulse
widths = [1.1, 1.2, 1.3]     # pulse widths sigma in units of tau_pi

temperature = 0.53       # 0.53 is 4 K, 2.65 is 20 K
alpha = 0.1              # phonon coupling
omega_c = 1.0            # phonon cutoff frequency
gamma = 0.01             # decay rate into the waveguide

d_t = 3                  # bin cutoff, at most d_t - 1 photons per time bin. Paper: 3 for N <= 4, 4 for N = 5, 6
bond_max = 1024          # 4096 for N = 5, 6

# ------------------ Setup ------------------
bath = Bath(alpha, omega_c, temperature)
B2 = bath.zpl_weight()
n_op = qmps.sigmaplus() @ qmps.sigmaminus()

if model == "exact":
    tn = process_tensor(bath)
    R = bath.polaron_shift()
    gamma_wg, gamma_loss = gamma, 0
elif model == "zpl-loss":                     # only the zero-phonon line couples to the waveguide
    tn = process_tensor(Bath(0, omega_c, temperature))
    R = 0
    gamma_wg, gamma_loss = B2 * gamma, (1 - B2) * gamma
else:
    tn = process_tensor(Bath(0, omega_c, temperature))
    R = 0
    gamma_wg, gamma_loss = gamma, 0

tau_pi = np.pi**1.5 / (8 * gamma * photon_num)

for width in widths:
    sigma = width * tau_pi
    center = 4 * sigma
    tmax = center + 8 / gamma                 # Fig. 5: center + 4 * sigma + 8 / gamma
    delta_t = min(0.5, round(0.1 * sigma, 2))      # time-bin width, a multiple of 0.01 ps. Fig. 5: see data/

    gamma_l, gamma_r = qmps.coupling("chiral_r", gamma=gamma_wg)
    params = qmps.parameters.InputParams(
        delta_t=delta_t, tmax=tmax, d_sys_total=np.array([2]), d_t_total=np.array([d_t]),
        gamma_l=gamma_l, gamma_r=gamma_r, bond_max=bond_max)

    # Hamiltonian times delta_t. The term with R cancels the polaron shift, so the pulse is resonant
    # with the zero-phonon line
    Hm = np.sqrt(gamma_r) * (np.kron(qmps.sigmaplus(), qmps.delta_b(delta_t, d_t))
                             + np.kron(qmps.sigmaminus(), qmps.delta_b_dag(delta_t, d_t)))
    Hm = Hm + delta_t * R * np.kron(n_op, np.eye(d_t))
    c_ops = [np.sqrt(gamma_loss) * np.kron(qmps.sigmaminus(), np.eye(d_t))]
    L = liouvillian(Hm / delta_t, c_ops)

    # ------------------ Time evolution ------------------
    pulse_env = qmps.states.gaussian_envelope(tmax, params, sigma, center)
    i_n0 = convert_to_dm(fock_pulse(pulse_env, photon_num, params))
    i_s0 = (np.eye(2) - n_op).reshape(1, 4, 1)       # emitter starts in |g><g|
    bins = t_evol_mar_tn(L, i_s0, i_n0, params, tn)

    # ------------------ Photon statistics of the input mode ------------------
    p = mode_photon_distribution(bins.correlation_bins, pulse_env, photon_num)
    print(f"{model}, N = {photon_num}, sigma = {width} tau_pi: 1 - F = {1 - p[photon_num - 1]:.5f}, "
          f"trace error {bins.trace_error:.1e}, largest bond {max(len(s) for s in bins.schmidt)}")
    print("p(n) =", *[f"{x:.5f}" for x in p])

    del bins, i_n0       # free the memory before the next width
