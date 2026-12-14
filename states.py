"""
Fock-state input pulse as an MPS.

This is the generator of the development version of QwaveMPS for one channel. In QwaveMPS 1.0 the bond
dimension of the pulse is tied to the bin cutoff d_t. Here it is N + 1 for every d_t, so that N photons
can be used with a smaller bin cutoff.
"""
import numpy as np
from ncon import ncon
from scipy.special import factorial

from QwaveMPS.simulation import _svd_tensors


def _fock_pulse_ak(dt, photon_num, pulse_env_k):
    """Tensor of one time bin: i photons in the bin raise the bond index by i."""
    photon_dim = photon_num + 1
    ak = np.zeros([photon_dim, dt, photon_dim], dtype=complex)
    indices = np.arange(photon_dim)
    for i in range(min(dt, photon_dim)):
        ak[indices[:photon_dim - i], i, indices[i:]] = pulse_env_k**i / np.sqrt(factorial(i))
    return ak


def fock_pulse(pulse_env, photon_num, params):
    """
    Fock state with photon_num photons in the mode pulse_env.

    Parameters
    ----------
    pulse_env : ndarray
        Pulse envelope, one value per time bin (can be unnormalized).

    photon_num : int
        Number of photons.

    params : InputParams
        Input parameters of QwaveMPS (d_t_total).

    Returns
    -------
    List of time bins with the orthogonality center in the first bin.
    """
    d_t = int(np.prod(params.d_t_total))
    pulse_env = pulse_env / np.sqrt(np.sum(np.abs(pulse_env) ** 2))
    bins = [_fock_pulse_ak(d_t, photon_num, xi) for xi in pulse_env]
    bins[0] = bins[0][:1] * np.sqrt(factorial(photon_num))       # no photons before the first bin
    bins[-1] = bins[-1][:, :, -1:]                               # all photons after the last bin

    for k in range(len(bins) - 1, 0, -1):
        cont = ncon([bins[k - 1], bins[k]], [[-1, -2, 1], [1, -3, -4]])
        i_n, stemp, bins[k] = _svd_tensors(cont, photon_num + 1, d_t, d_t)
        bins[k - 1] = i_n * stemp[None, None, :]
    return bins
