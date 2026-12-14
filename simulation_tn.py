"""
Time evolution of an emitter that is coupled to a waveguide and to a phonon bath.

The waveguide is a density-matrix time-bin MPS, as in QwaveMPS. The phonon bath is a uniform process
tensor from iTEBD-TEMPO. Its open bond is an extra (auxiliary) leg of the system bin, so the system bin
has the legs (left bond, system, auxiliary, right bond).

    t_evol_mar_tn    no delay, vacuum or pulse input
    t_evol_nmar_tn   time-delayed feedback (mirror)

Both are used like t_evol_mar and t_evol_nmar of QwaveMPS.
"""
import numpy as np
from ncon import ncon
from scipy.linalg import expm, svd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from QwaveMPS.operators import swap
from QwaveMPS.parameters import Bins
from QwaveMPS.states import wg_ground

from operators_dm import absorb_left_env, absorb_right_env, convert_to_dm, reshape_liouvillian, trace_left


# ------------------------------
# Singular value decomposition
# ------------------------------

def _svd(M):
    try:
        return svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        return svd(M, full_matrices=False, lapack_driver="gesvd")


def _svd_tensor_blocks(tensor, bond_max, d1, d2, tol):
    """
    Block-wise SVD of tensor (chiL, d1, d2, chiR), reshaped to the matrix (chiL*d1, d2*chiR).

    Every step conserves the number of excitations in ket and bra, so the matrix is block diagonal up to
    a permutation. The blocks are the connected components of its nonzero pattern, and each block gets
    its own SVD. Singular values below tol times the sum of all singular values are discarded.

    Returns
    -------
    U : (chiL, d1, chi), S : (chi,), Vh : (chi, d2, chiR)
    """
    chiL, chiR = tensor.shape[0], tensor.shape[-1]
    M = tensor.reshape(chiL * d1, d2 * chiR)
    m, n = M.shape

    # The input pulse has numerical noise of about 1e-17 in entries that are zero by symmetry.
    # Entries below 1e-13 of the largest one are treated as zero, otherwise they connect the blocks.
    row, col = np.nonzero(np.abs(M) > 1e-13 * np.abs(M).max())
    graph = coo_matrix((np.ones(len(row)), (row, col + m)), shape=(m + n, m + n))
    n_blocks, label = connected_components(graph, directed=False)

    blocks = []
    for b in range(n_blocks):
        rows, cols = np.flatnonzero(label[:m] == b), np.flatnonzero(label[m:] == b)
        if len(rows) and len(cols):
            blocks.append((rows, cols, *_svd(M[np.ix_(rows, cols)])))

    # one truncation for all blocks together
    S = np.concatenate([s for _, _, _, s, _ in blocks])
    order = np.argsort(-S)
    chi = len(S)
    if tol > 0:
        chi = max(1, int(np.sum(S / S.sum() >= tol)))
    keep = np.sort(order[:min(chi, bond_max)])

    U = np.zeros((m, len(keep)), dtype=M.dtype)
    Vh = np.zeros((len(keep), n), dtype=M.dtype)
    offset, new = 0, 0
    for rows, cols, u, s, vh in blocks:
        sel = keep[(keep >= offset) & (keep < offset + len(s))] - offset
        U[np.ix_(rows, np.arange(new, new + len(sel)))] = u[:, sel]
        Vh[np.ix_(np.arange(new, new + len(sel)), cols)] = vh[sel]
        offset += len(s)
        new += len(sel)
    return U.reshape(chiL, d1, -1), S[keep], Vh.reshape(-1, d2, chiR)


# ------------------------------
# Phonon bath
# ------------------------------

def _phonon_propagators(tn, delta_t):
    """
    Phonon propagators of the first and the second half of a time step delta_t (Strang splitting).

    The process tensor is diagonal in the system index s, so m steps of it are the matrix power
    f[:, s, :]^m on the auxiliary leg. For an odd number of steps the first half gets one step more.
    """
    steps = int(round(delta_t / tn.delta))
    if steps < 1 or abs(steps * tn.delta - delta_t) > 1e-9:
        raise ValueError("delta_t must be a multiple of the time step of the process tensor")
    f = np.moveaxis(tn.f[:, :-1, :], 1, 0)          # f[s, a, a'], the last index of tn.f is the trace
    P1 = np.array([np.linalg.matrix_power(fs, steps - steps // 2) for fs in f])
    P2 = np.array([np.linalg.matrix_power(fs, steps // 2) for fs in f])
    return P1, P2


def _phonon_step(i_s, P):
    """Apply P[s, a, a'] to a tensor i_s[s, ..., a]."""
    shape = i_s.shape
    return np.matmul(i_s.reshape(shape[0], -1, shape[-1]), P).reshape(shape)


# ------------------------------
# Time evolution
# ------------------------------

def _prepare_dm_input_bins(i_n0, params, n):
    if i_n0 is None:
        return [convert_to_dm(wg_ground(params.d_t))] * n
    return i_n0


def _closed_bin(rho):
    """Reduced density matrix of one bin in the format [left, tensor, right] of QwaveMPS."""
    return [np.ones((1, 1)), np.asarray(rho).reshape(1, -1, 1), np.ones((1, 1))]


def _trace_error(sbins):
    """Largest deviation of Tr(rho_s) from 1. It measures the truncation of the MPS."""
    d = int(np.sqrt(sbins[0][1].shape[1]))
    return max(abs(np.trace(b[1].reshape(d, d)) - 1) for b in sbins)


def t_evol_mar_tn(L, i_s0, i_n0, params, tn, tol=1e-8):
    """
    Time evolution without delay times, with a phonon bath.

    Parameters
    ----------
    L : ndarray
        Liouvillian of the system and one time bin (in this order), without the phonon bath.
        The evolution operator of one time step is expm(L*delta_t).

    i_s0 : ndarray
        Initial system bin (1, d_sys^2, 1) as a density matrix. The bath is in thermal equilibrium.

    i_n0 : list[ndarray] or None
        Input time bins as density matrices. None is vacuum.

    params : InputParams
        Input parameters of QwaveMPS (delta_t, tmax, bond_max, d_t_total, d_sys_total).

    tn : iTEBD_TEMPO
        Process tensor of the phonon bath (f, v_l, v_r, delta), see phonon_bath.py.

    tol : float
        Relative tolerance of the SVD.

    Returns
    -------
    Bins of QwaveMPS with system_states and output_field_states (reduced density matrices of the system
    and of each output bin), correlation_bins (the MPS of the output field) and schmidt.
    """
    delta_t = params.delta_t
    bond = params.bond_max
    d_t = int(np.prod(params.d_t_total)) ** 2
    d_sys = int(np.prod(params.d_sys_total)) ** 2
    d_aux = tn.v_l.shape[0]
    n = int(params.tmax / delta_t)
    i_ns = _prepare_dm_input_bins(i_n0, params, n)

    U = reshape_liouvillian(expm(L * delta_t), [np.sqrt(d_sys), np.sqrt(d_t)])
    U = U.reshape(d_sys * d_t, d_sys * d_t)
    P1, P2 = _phonon_propagators(tn, delta_t)

    tr_w = np.eye(int(np.sqrt(d_t)), dtype=complex).reshape(-1)
    tr_s = np.eye(int(np.sqrt(d_sys)), dtype=complex).reshape(-1)

    # traced input bins to the right of each time step
    R_suffix = [None] * (len(i_ns) + 1)
    R_suffix[-1] = np.ones(1, dtype=complex)
    for k in range(len(i_ns) - 1, -1, -1):
        R_suffix[k] = np.tensordot(i_ns[k], tr_w, axes=([1], [0])) @ R_suffix[k + 1]

    sbins = [_closed_bin(i_s0)]
    tbins = []
    cor_list = []
    schmidt = [np.zeros(1)]
    left = np.ones(1, dtype=complex)

    i_s = np.einsum("a,lsr->slra", tn.v_l, i_s0)     # system bin with the legs (s, l, r, a)
    for k in tqdm(range(n), desc="t_evol_mar_tn"):
        # first half of the phonon evolution, interaction with the time bin, second half
        i_s = _phonon_step(i_s, P1)
        phi = np.tensordot(i_s, i_ns[k], axes=([2], [0])).transpose(0, 3, 1, 4, 2)     # (s, t, l, r, a)
        shape = phi.shape
        phi = (U @ phi.reshape(d_sys * d_t, -1)).reshape(shape)
        phi = _phonon_step(phi, P2)

        # reduced density matrices, from the state before the truncation
        rho = np.tensordot(np.tensordot(phi, tn.v_r, axes=([4], [0])), R_suffix[k + 1], axes=([3], [0]))
        rho = np.tensordot(rho, left, axes=([2], [0]))                                 # (s, t)
        sbins.append(_closed_bin(rho @ tr_w))
        tbins.append(_closed_bin(tr_s @ rho))

        # swap of system and time bin: one SVD with the time bin on the left
        chiL, chiR = shape[2], shape[3]
        phi = phi.transpose(2, 1, 0, 4, 3).reshape(chiL, d_t, d_sys * d_aux, chiR)     # (l, t, s a, r)
        i_n, stemp, i_st = _svd_tensor_blocks(phi, bond, d_t, d_sys * d_aux, tol)
        i_st = i_st.reshape(-1, d_sys, d_aux, chiR)
        i_s = (stemp[:, None, None, None] * i_st).transpose(1, 0, 3, 2)

        cor_list.append(i_n)
        schmidt.append(stemp)
        left = left @ np.tensordot(i_n, tr_w, axes=([1], [0]))

    # the last time bin is the orthogonality center, then the traced system and the rest of the input
    cor_list[-1] = i_n * stemp[None, None, :]
    cor_list.append((np.einsum("s,a,lsar->lr", tr_s, tn.v_r, i_st) @ R_suffix[n])[:, None])

    bins = Bins(system_states=sbins, output_field_states=tbins, input_field_states=[],
                correlation_bins=cor_list, schmidt=schmidt)
    bins.trace_error = _trace_error(sbins)
    return bins


def t_evol_nmar_tn(L, i_s0, i_n0, params, tn, tol=1e-8):
    """
    Time evolution with time-delayed feedback (delay params.tau) and a phonon bath.

    Parameters
    ----------
    L : ndarray
        Liouvillian of the feedback bin, the system and the present time bin (in this order), without the
        phonon bath, e.g. from hamiltonian_1tls_feedback of QwaveMPS.

    i_s0, i_n0, params, tn, tol :
        As in t_evol_mar_tn. params.tau must be at least 2*delta_t.

    Returns
    -------
    Bins of QwaveMPS with system_states, loop_field_states and output_field_states (reduced density
    matrices of the system, of each bin that enters the feedback loop and of each output bin),
    correlation_bins (the MPS of the output field, the last tensor also contains the traced loop and
    system) and schmidt.
    """
    delta_t = params.delta_t
    bond = params.bond_max
    d_t = int(np.prod(params.d_t_total)) ** 2
    d_sys = int(np.prod(params.d_sys_total)) ** 2
    d_aux = tn.v_l.shape[0]
    n = int(round(params.tmax / delta_t, 0))
    l = int(round(params.tau / delta_t, 0))          # time steps between system and feedback
    if l < 2:
        raise ValueError("tau must be at least 2*delta_t")
    i_ns = _prepare_dm_input_bins(i_n0, params, n)

    U = reshape_liouvillian(expm(L * delta_t), [np.sqrt(d_t), np.sqrt(d_sys), np.sqrt(d_t)])
    P1, P2 = _phonon_propagators(tn, delta_t)
    swap_t_t = swap(d_t, d_t)

    tr_w = np.eye(int(np.sqrt(d_t)), dtype=complex).reshape(-1)
    tr_s = np.eye(int(np.sqrt(d_sys)), dtype=complex).reshape(-1)

    R_suffix = [None] * (len(i_ns) + 1)
    R_suffix[-1] = np.ones((1, 1), dtype=complex)
    for k in range(len(i_ns) - 1, -1, -1):
        R_suffix[k] = absorb_right_env(R_suffix[k + 1], i_ns[k], tr_w)

    sbins = [_closed_bin(i_s0)]
    tbins = []
    taubins = []
    cor_list = []
    schmidt = [np.zeros(1)]
    left_iter = np.ones((1, 1))

    nbins = [convert_to_dm(wg_ground(params.d_t))] * l       # the loop starts in vacuum
    i_stemp = ncon([tn.v_l, i_s0], [[-3], [-1, -2, -4]])     # system bin with the legs (l, s, a, r)

    for k in tqdm(range(n), desc="t_evol_nmar_tn"):
        # swap the feedback bin until it is next to the system
        i_tau = nbins[k]
        for i in range(k, k + l - 1):
            swaps = ncon([i_tau, nbins[i + 1], swap_t_t], [[-1, 5, 2], [2, 6, -4], [-2, -3, 5, 6]])
            nbins[i], stemp, i_t = _svd_tensor_blocks(swaps, bond, d_t, d_t, tol)
            i_tau = stemp[:, None, None] * i_t
        left_total = ncon([left_iter, trace_left(nbins[k:-1], tr_w)], [[-1, 1], [1, -2]])

        # make the system bin the orthogonality center
        i_1 = ncon([i_tau, i_stemp], [[-1, -2, 1], [1, -3, -4, -5]])
        chiR = i_1.shape[-1]
        i_t, stemp, i_s = _svd_tensor_blocks(i_1, bond, d_t, d_sys * d_aux, tol)
        i_s = (stemp[:, None, None] * i_s).reshape(-1, d_sys, d_aux, chiR)

        # first half of the phonon evolution
        i_s = _phonon_step(i_s.transpose(1, 0, 3, 2), P1).transpose(1, 0, 3, 2)

        # interaction of feedback bin, system and present time bin
        phi1 = ncon([i_t, i_s, i_ns[k], U],
                    [[-1, 3, 1], [1, 4, -4, 2], [2, 5, -6], [-2, -3, -5, 3, 4, 5]])
        chiR = phi1.shape[-1]
        i_t, stemp, i_2 = _svd_tensor_blocks(phi1, bond, d_t, d_sys * d_aux * d_t, tol)
        i_2 = stemp[:, None, None] * i_2
        i_s, stemp, i_n = _svd_tensor_blocks(i_2, bond, d_sys * d_aux, d_t, tol)
        i_s = (i_s * stemp[None, None, :]).reshape(-1, d_sys, d_aux, len(stemp))

        # second half of the phonon evolution
        i_s = _phonon_step(i_s.transpose(1, 0, 3, 2), P2).transpose(1, 0, 3, 2)

        left = absorb_left_env(left_total, i_t, tr_w)
        right = absorb_right_env(R_suffix[k + 1], i_n, tr_w)
        sbins.append(_closed_bin(ncon([left, i_s, tn.v_r, right], [[-1, 1], [1, -2, 2, 3], [2], [3, -3]])))

        # swap of system and present time bin
        phi2 = ncon([i_s, i_n], [[-1, -3, -4, 1], [1, -2, -5]])
        i_n, stemp, i_stemp = _svd_tensor_blocks(phi2, bond, d_t, d_sys * d_aux, tol)
        i_stemp = i_stemp.reshape(-1, d_sys, d_aux, chiR)
        i_n = i_n * stemp[None, None, :]

        # move the orthogonality center to the feedback bin
        cont = ncon([i_t, i_n], [[-1, -2, 1], [1, -3, -4]])
        i_t, stemp, i_n = _svd_tensor_blocks(cont, bond, d_t, d_t, tol)
        i_tau = i_t * stemp[None, None, :]
        schmidt.append(stemp)

        left = absorb_left_env(left_total, i_tau, tr_w)
        right = ncon([i_stemp, tr_s, tn.v_r, R_suffix[k + 1]], [[-1, 1, 2, 3], [1], [2], [3, -2]])
        tbins.append(_closed_bin(ncon([left, i_n, right], [[-1, 1], [1, -2, 2], [2, -3]])))
        right = absorb_right_env(right, i_n, tr_w)
        taubins.append(_closed_bin(ncon([left_total, i_tau, right], [[-1, 1], [1, -2, 2], [2, -3]])))

        nbins[k + l - 1] = i_tau
        nbins.append(i_n)

        # swap the feedback bin back
        for i in range(k + l - 1, k, -1):
            swaps = ncon([nbins[i - 1], i_tau, swap_t_t], [[-1, 5, 2], [2, 6, -4], [-2, -3, 5, 6]])
            i_t, stemp, nbins[i] = _svd_tensor_blocks(swaps, bond, d_t, d_t, tol)
            i_tau = i_t * stemp[None, None, :]
        nbins[k] = i_t
        nbins[k + 1] = stemp[:, None, None] * nbins[k + 1]        # orthogonality center of the next step

        left_iter = absorb_left_env(left_iter, nbins[k], tr_w)
        cor_list.append(nbins[k])
        nbins[k] = None

    # last tensor: the traced bins in the loop and the traced system
    out = ncon([trace_left(nbins[n:], tr_w), i_stemp, tr_s, tn.v_r, R_suffix[n]],
               [[-1, 1], [1, 2, 3, 4], [2], [3], [4, -2]])
    cor_list.append(out)

    bins = Bins(system_states=sbins, output_field_states=taubins, input_field_states=[],
                correlation_bins=cor_list, schmidt=schmidt, loop_field_states=tbins)
    bins.trace_error = _trace_error(sbins)
    return bins
