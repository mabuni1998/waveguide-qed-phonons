"""
Superoperators and density-matrix MPS helpers, in the style of QwaveMPS.

A density matrix is stored as a row-major vector, vec(rho)[i*d + j] = rho[i, j].
"""
import numpy as np
from ncon import ncon


def reshape_liouvillian(Lmat, dims):
    """
    Reshape a superoperator on the full space into a tensor with one leg per subsystem.

    Lmat acts on the row-major vector of the full density matrix, with d = prod(dims). The result has
    shape (d1^2, ..., dn^2, d1^2, ..., dn^2), outputs first. Leg k is the row-major vector (i_k, j_k).
    """
    dims = np.asarray(dims, dtype=int)
    n = len(dims)
    d = int(np.prod(dims))
    if Lmat.shape != (d * d, d * d):
        raise ValueError(f"Expected Lmat shape {(d*d, d*d)}, got {Lmat.shape}")

    # axes: (i1..in, j1..jn) out, then (i1..in, j1..jn) in
    L = Lmat.reshape(*dims, *dims, *dims, *dims)
    perm = []
    for k in range(n):
        perm += [k, n + k]
    for k in range(n):
        perm += [2 * n + k, 3 * n + k]
    return np.transpose(L, perm).reshape(*(dims * dims), *(dims * dims))


def spre(op):
    """Left multiplication, rho -> op @ rho."""
    return np.kron(op, np.eye(op.shape[0], dtype=op.dtype))


def spost(op):
    """Right multiplication, rho -> rho @ op."""
    return np.kron(np.eye(op.shape[0], dtype=op.dtype), op.T)


def lindblad_dissipator(a, gamma=1.0):
    """Lindblad dissipator gamma * (a rho a^dag - 1/2 {a^dag a, rho})."""
    adag = a.conj().T
    adag_a = adag @ a
    return gamma * (spre(a) @ spost(adag) - 0.5 * spre(adag_a) - 0.5 * spost(adag_a))


def liouvillian(H, c_ops=None):
    """Liouvillian of a Hamiltonian H and a list of collapse operators c_ops."""
    L = -1.0j * (spre(H) - spost(H))
    if c_ops is not None:
        L += sum(lindblad_dissipator(c_op) for c_op in c_ops)
    return L


def convert_to_dm(inputs):
    """MPS tensors (chiL, d, chiR) of a pure state -> tensors (chiL^2, d^2, chiR^2) of |psi><psi|."""
    if isinstance(inputs, list):
        return [convert_to_dm(A) for A in inputs]
    chiL, d, chiR = inputs.shape
    W = inputs[:, None, :, None, :, None] * np.conj(inputs)[None, :, None, :, None, :]
    return W.reshape(chiL * chiL, d * d, chiR * chiR)


def expval_dm(bin_in, op_super):
    """Expectation value of a superoperator for a bin [left, tensor, right]."""
    left, A, right = bin_in
    tr = np.eye(int(np.sqrt(A.shape[1])), dtype=np.complex128).reshape(-1)
    return ncon([left, A, op_super, tr, right],
                [[-1, 1], [1, 2, 4], [3, 2], [3], [4, -2]])[0, 0]


def expvals_dm(bins_in, op_super):
    """expval_dm for a list of bins, e.g. Bins.system_states."""
    return np.array([expval_dm(b, op_super) for b in bins_in])


def absorb_right_env(R, A, tr_w):
    """Trace the bin A and absorb it into the environment R on its right."""
    return ncon([A, tr_w, R], [[-1, 1, 2], [1], [2, -2]])


def absorb_left_env(left, A, tr_w):
    """Trace the bin A and absorb it into the environment on its left."""
    return ncon([left, tr_w, A], [[-1, 1], [2], [1, 2, -2]])


def trace_left(lefts, tr_w):
    """Trace a list of neighboring bins."""
    if len(lefts) == 0:
        return np.ones((1, 1))
    left = ncon([lefts[0], tr_w], [[-1, 1, -2], [1]])
    for A in lefts[1:]:
        left = absorb_left_env(left, A, tr_w)
    return left
