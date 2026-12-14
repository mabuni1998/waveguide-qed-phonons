"""
Phonon bath: spectral density, bath correlation function and the process tensor of iTEBD-TEMPO.

Units are ps and 1/ps with hbar = 1. Temperatures are given as k_B T / hbar: 0.53/ps is 4 K and 2.65/ps is 20 K.
"""
import os
from types import SimpleNamespace

import numpy as np

from iTEBD_TEMPO import iTEBD_TEMPO


class Bath:
    """
    Acoustic phonons with the spectral density J(nu) = alpha nu^3 exp(-(nu/omega_c)^2).

    To use another bath, change spectral_density. The frequency grid has to cover the range of J.
    """

    def __init__(self, alpha, omega_c, temperature):
        self.alpha = alpha
        self.omega_c = omega_c
        self.temperature = temperature
        x, w = np.polynomial.legendre.leggauss(400)         # integrals over nu from 0 to 8 omega_c
        self.nu, self.w = 4 * omega_c * (x + 1), 4 * omega_c * w
        self.J = self.spectral_density(self.nu)
        self.coth = 1 / np.tanh(self.nu / (2 * temperature))

    def spectral_density(self, nu):
        return self.alpha * nu**3 * np.exp(-(nu / self.omega_c) ** 2)

    def f(self, tau):
        """Bath correlation function, int dnu J [coth(nu/2T) cos(nu tau) - i sin(nu tau)]."""
        x = self.nu * tau
        return np.sum(self.w * self.J * (self.coth * np.cos(x) - 1j * np.sin(x)))

    def phi(self, tau):
        """Phonon propagator, int dnu J/nu^2 [coth(nu/2T) cos(nu tau) - i sin(nu tau)]."""
        x = np.multiply.outer(tau, self.nu)
        return (self.coth * np.cos(x) - 1j * np.sin(x)) @ (self.w * self.J / self.nu**2)

    def zpl_weight(self):
        """<B>^2, the fraction of the emission in the zero-phonon line."""
        return float(np.exp(-self.phi(0.0).real))

    def polaron_shift(self):
        """R = int dnu J/nu. The bath shifts the transition by -R."""
        return float(np.sum(self.w * self.J / self.nu))


def process_tensor(bath, delta=0.01, n_c=999, rtol=1e-10, folder="data"):
    """
    Process tensor of the bath for the coupling operator |e><e|.

    Parameters
    ----------
    bath : Bath
    delta : float
        Time step of the process tensor.
    n_c : int
        Memory time in steps of delta. It has to cover the decay of bath.f.
    rtol : float
        Relative tolerance of the SVD.
    folder : str
        The process tensor is stored here and loaded the next time. The two that were used in the paper
        are already in data/.

    Returns
    -------
    Object with f (bond, s, bond), the boundary vectors v_l and v_r, and delta.
    """
    if bath.alpha == 0:
        return SimpleNamespace(f=np.ones((1, 5, 1)), v_l=np.ones(1), v_r=np.ones(1), delta=delta)

    filename = os.path.join(folder, f"process_tensor_alpha_{bath.alpha:g}_cutoff_{bath.omega_c:g}"
                                    f"_temp_{bath.temperature:g}_delta_{delta:g}_nc_{n_c}_rtol_{rtol:g}.npz")
    if not os.path.exists(filename):
        tn = iTEBD_TEMPO(np.array([0.0, 1.0]), delta, bath.f, n_c)
        tn.compute_f(rtol)
        np.savez(filename, f=tn.f, v_l=tn.v_l, v_r=tn.v_r)
    data = np.load(filename)
    return SimpleNamespace(f=data["f"], v_l=data["v_l"], v_r=data["v_r"], delta=delta)
