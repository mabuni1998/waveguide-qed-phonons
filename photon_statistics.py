"""
Observables of the output field, calculated from the correlation bins of simulation_tn.

    one_body_matrix            <a_i^dag a_j> for all pairs of time bins, e.g. for the spectrum
    mode_photon_distribution   photon-number distribution p(n) of one temporal mode
    indistinguishability       Hong-Ou-Mandel indistinguishability of a single photon
"""
import math

import numpy as np


def _annihilation(d_t):
    return np.diag(np.sqrt(np.arange(1, d_t)), 1).astype(complex)


def _close(A, op):
    """Trace the physical leg of a time bin with the operator op, Tr(op rho)."""
    return np.tensordot(A, op.T.reshape(-1), axes=([1], [0]))


def one_body_matrix(correlation_bins):
    """Matrix B_ij = <a_i^dag a_j> of the bin operators, in one sweep over the MPS."""
    bins, last = correlation_bins[:-1], correlation_bins[-1]
    M = len(bins)
    a = _annihilation(int(np.sqrt(bins[0].shape[1])))
    ad, ide = a.conj().T, np.eye(len(a))

    R = [None] * M + [last[:, 0]]                    # traced bins on the right
    for j in range(M - 1, -1, -1):
        R[j] = _close(bins[j], ide) @ R[j + 1]

    B = np.zeros((M, M), dtype=complex)
    V = np.zeros((M, max(A.shape[2] for A in bins)), dtype=complex)     # row i: a_i^dag inserted in bin i
    left = np.ones(1, dtype=complex)
    for j, A in enumerate(bins):
        chiL, _, chiR = A.shape
        B[:j, j] = V[:j, :chiL] @ (_close(A, a) @ R[j + 1])
        B[j, j] = left @ _close(A, ad @ a) @ R[j + 1]
        E = _close(A, ide)
        V[:j, :chiR] = V[:j, :chiL] @ E
        V[j, :chiR] = left @ _close(A, ad)
        left = left @ E
    iu = np.triu_indices(M, 1)
    B[iu[1], iu[0]] = np.conj(B[iu])
    return B


def mode_photon_distribution(correlation_bins, pulse_env, photon_num):
    """
    Photon-number distribution p(0), ..., p(photon_num) of the output field in the mode pulse_env.

    For the mode operator A = sum_i c_i a_i, the normally ordered characteristic function

        C(alpha) = <:exp(alpha A^dag + alpha^* A):>

    factorizes into one operator per time bin, so that each value costs one sweep over the MPS. Averaged
    over the phase of alpha it is the polynomial sum_k m_k |alpha|^(2k) / (k!)^2 with the factorial
    moments m_k = <A^dag^k A^k>. They follow from the values at photon_num + 1 radii and give p(n).
    All values of alpha are calculated in the same sweep.

    Parameters
    ----------
    correlation_bins : list[ndarray]
        Bins.correlation_bins of t_evol_mar_tn.
    pulse_env : ndarray
        Mode function, one value per time bin (can be unnormalized).
    photon_num : int
        Largest number of photons in the output field.
    """
    N = photon_num
    bins, last = correlation_bins[:-1], correlation_bins[-1]
    d_t = int(np.sqrt(bins[0].shape[1]))
    c = np.conj(np.asarray(pulse_env[:len(bins)], dtype=complex))
    c /= np.sqrt(np.sum(np.abs(c) ** 2))

    # values of alpha: N + 1 radii and N + 1 phases
    radii2 = np.clip(1 - np.cos(np.pi * (np.arange(N + 1) + 0.5) / (N + 1)), 1e-3, None)
    phases = 2 * np.pi * np.arange(N + 1) / (N + 1)
    alpha = (np.sqrt(radii2)[:, None] * np.exp(1j * phases)[None, :]).ravel()

    # :exp(u a^dag + v a): = sum_pq u^p v^q / (p! q!) a^dag^p a^q
    a = _annihilation(d_t)
    p, q = np.repeat(np.arange(d_t), d_t), np.tile(np.arange(d_t), d_t)
    ops = [np.linalg.matrix_power(a.conj().T, i) @ np.linalg.matrix_power(a, j)
           / (math.factorial(i) * math.factorial(j)) for i, j in zip(p, q)]
    W = np.stack([op.T.reshape(-1) for op in ops], axis=1)

    env = np.ones((len(alpha), 1), dtype=complex)
    for A, ci in zip(bins, c):
        if abs(ci) < 1e-12 * np.abs(c).max():                            # outside the pulse
            env = env @ _close(A, np.eye(d_t))
            continue
        u, v = alpha * np.conj(ci), np.conj(alpha) * ci
        coef = u[:, None] ** p * v[:, None] ** q
        K = np.tensordot(A, W, axes=([1], [0]))                          # (chiL, chiR, pq)
        Y = (env @ K.reshape(K.shape[0], -1)).reshape(len(alpha), K.shape[1], -1)
        env = np.einsum("xrp,xp->xr", Y, coef)
    C = (env @ last)[:, 0].reshape(N + 1, N + 1).mean(axis=1)

    fac = np.array([math.factorial(k) for k in range(N + 1)], dtype=float)
    m = np.linalg.solve(np.vander(radii2, N + 1, increasing=True), C).real * fac**2
    return np.array([sum((-1) ** (k - n) * m[k] / (fac[n] * fac[k - n]) for k in range(n, N + 1))
                     for n in range(N + 1)])


def indistinguishability(correlation_bins):
    """
    Indistinguishability of a single photon from the purity of the output field.

    The vacuum part p_vac is removed: I = (Tr(rho^2) - p_vac^2) / (1 - p_vac)^2.

    Returns
    -------
    I, p_vac
    """
    bins, last = correlation_bins[:-1], correlation_bins[-1][:, 0]
    d_t = int(np.sqrt(bins[0].shape[1]))
    vacuum = np.zeros((d_t, d_t))
    vacuum[0, 0] = 1

    purity = np.ones((1, 1), dtype=complex)
    trace = np.ones(1, dtype=complex)
    p_vac = np.ones(1, dtype=complex)
    for A in bins:
        purity = np.einsum("ab,apc,bpd->cd", purity, A, A.conj(), optimize=True)
        trace = trace @ _close(A, np.eye(d_t))
        p_vac = p_vac @ _close(A, vacuum)
    trace = (trace @ last).real
    purity = (last @ purity @ last.conj()).real / trace**2
    p_vac = (p_vac @ last).real / trace
    return (purity - p_vac**2) / (1 - p_vac) ** 2, p_vac
