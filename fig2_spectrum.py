"""
Fig. 2: spectrum of the photon emitted by an initially excited emitter that is coupled to phonons.
"""
import matplotlib.pyplot as plt
import numpy as np
import QwaveMPS as qmps

from operators_dm import liouvillian
from phonon_bath import Bath, process_tensor
from photon_statistics import one_body_matrix
from simulation_tn import t_evol_mar_tn

# ------------------ Parameters (ps and 1/ps) ------------------
temperature = 0.53       # 0.53 is 4 K, 2.65 is 20 K
alpha = 0.1              # phonon coupling, 0 is no phonons
omega_c = 1.0            # phonon cutoff frequency
gamma = 0.01             # decay rate into the waveguide

delta_t = 0.2            # time-bin width
tmax = 1200              # 12 lifetimes
d_t = 2                  # at most one photon per time bin
bond_max = 256

# ------------------ Setup ------------------
bath = Bath(alpha, omega_c, temperature)
tn = process_tensor(bath)
R = bath.polaron_shift()

gamma_l, gamma_r = qmps.coupling("chiral_r", gamma=gamma)
params = qmps.parameters.InputParams(
    delta_t=delta_t, tmax=tmax, d_sys_total=np.array([2]), d_t_total=np.array([d_t]),
    gamma_l=gamma_l, gamma_r=gamma_r, bond_max=bond_max)

# Hamiltonian times delta_t. The term with R cancels the polaron shift, so omega = 0 is the zero-phonon line
n_op = qmps.sigmaplus() @ qmps.sigmaminus()
Hm = np.sqrt(gamma_r) * (np.kron(qmps.sigmaplus(), qmps.delta_b(delta_t, d_t))
                         + np.kron(qmps.sigmaminus(), qmps.delta_b_dag(delta_t, d_t)))
Hm = Hm + delta_t * R * np.kron(n_op, np.eye(d_t))
L = liouvillian(Hm / delta_t)

# ------------------ Time evolution ------------------
i_s0 = n_op.reshape(1, 4, 1)          # emitter starts in |e><e|
bins = t_evol_mar_tn(L, i_s0, None, params, tn)
print(f"trace error {bins.trace_error:.1e}, largest bond {max(len(s) for s in bins.schmidt)}")

# ------------------ Spectrum ------------------
B = one_body_matrix(bins.correlation_bins)
n_photons = np.trace(B).real
print(f"number of emitted photons {n_photons:.5f}")

t = np.arange(len(B)) * delta_t
omega = np.unique(np.concatenate([np.linspace(-3, 3, 1201), np.linspace(-0.15, 0.15, 601)]))
S = np.empty(len(omega))
for i in range(0, len(omega), 200):
    V = np.exp(1j * np.outer(t, omega[i:i + 200]))
    S[i:i + 200] = np.sum(V.conj() * (B @ V), axis=0).real
S = S * delta_t / (2 * np.pi * n_photons)       # normalized to unit area

np.savetxt("spectrum.csv", np.column_stack([omega, S]), delimiter=",", header="omega (1/ps),S (ps)", comments="")

plt.semilogy(omega, S)
plt.xlabel(r"$\omega$ (1/ps)")
plt.ylabel(r"$S(\omega)$ (ps)")
plt.savefig("spectrum.pdf")
