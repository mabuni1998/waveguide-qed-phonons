"""
Fig. 3: initially excited emitter in front of a mirror (time-delayed feedback), with phonons.
"""
import matplotlib.pyplot as plt
import numpy as np
import QwaveMPS as qmps

from operators_dm import expvals_dm, liouvillian, spre
from phonon_bath import Bath, process_tensor
from photon_statistics import indistinguishability
from simulation_tn import t_evol_nmar_tn

# ------------------ Parameters (ps and 1/ps) ------------------
temperature = 0.53       # 0.53 is 4 K, 2.65 is 20 K
alpha = 0.1              # phonon coupling, 0 is no phonons
omega_c = 1.0            # phonon cutoff frequency
gamma = 0.01             # total decay rate without the mirror
tau = 1.0                # round-trip time to the mirror: 0.2, 0.5, 1, 2, 3, 5 in the paper
phase = 0                # round-trip phase, 0 is constructive feedback

delta_t = 0.1            # time-bin width
tmax = 400
d_t = 2                  # at most one photon per time bin
bond_max = 256

# ------------------ Setup ------------------
bath = Bath(alpha, omega_c, temperature)
tn = process_tensor(bath)
R = bath.polaron_shift()

gamma_l, gamma_r = qmps.coupling("symmetrical", gamma=gamma)
params = qmps.parameters.InputParams(
    delta_t=delta_t, tmax=tmax, d_sys_total=np.array([2]), d_t_total=np.array([d_t]),
    gamma_l=gamma_l, gamma_r=gamma_r, bond_max=bond_max, tau=tau, phase=phase)

# Hamiltonian times delta_t (feedback bin, emitter, present bin). The term with R cancels the polaron shift
n_op = qmps.sigmaplus() @ qmps.sigmaminus()
Hm = qmps.hamiltonian_1tls_feedback(params)
Hm = Hm + delta_t * R * np.kron(np.kron(np.eye(d_t), n_op), np.eye(d_t))
L = liouvillian(Hm / delta_t)

# ------------------ Time evolution ------------------
i_s0 = n_op.reshape(1, 4, 1)          # emitter starts in |e><e|
bins = t_evol_nmar_tn(L, i_s0, None, params, tn)
print(f"trace error {bins.trace_error:.1e}, largest bond {max(len(s) for s in bins.schmidt)}")

# ------------------ Observables ------------------
population = expvals_dm(bins.system_states, spre(qmps.tls_pop())).real
I, p_vac = indistinguishability(bins.correlation_bins)
print(f"indistinguishability {I:.5f}, vacuum probability {p_vac:.1e}")

t = np.arange(len(population)) * delta_t
np.savetxt("mirror.csv", np.column_stack([t, population]), delimiter=",",
           header="t (ps),excited-state population", comments="")

plt.plot(t, population)
plt.xlabel("$t$ (ps)")
plt.ylabel("Excited-state population")
plt.savefig("mirror.pdf")
