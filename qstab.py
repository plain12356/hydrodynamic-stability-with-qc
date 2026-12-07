"""
qstab.py -- classical reference pipeline for "Hydrodynamic stability as a ground-state problem".

Everything lives on a qubit-sized wall-normal grid: N = 2**n interior points on y in (-1, 1),
second-order finite differences, so a field is a 2**n amplitude vector (plus one qubit for the
velocity component where needed).

Contents
  * finite-difference operators (Dirichlet D^2, clamped biharmonic D^4)
  * energy stability of plane Couette / Poiseuille flow, streamwise-independent modes (alpha = 0)
  * Orr-Sommerfeld for plane Poiseuille flow (2D modes, beta = 0)
  * Pauli decomposition, per-shot variance (naive per-term vs basis-adapted settings)
  * Schmidt ranks across qubit cuts (MPS / QTT bond dimension)

Conventions: Re based on centreline velocity and half-width; Couette U = y, Poiseuille U = 1 - y^2.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from scipy.optimize import brentq, minimize_scalar


# ----------------------------------------------------------------------------- grid & operators
def grid(n):
    N = 2 ** n
    h = 2.0 / (N + 1)
    y = -1.0 + h * np.arange(1, N + 1)
    return N, h, y


def d2_dirichlet(N, h):
    """3-point second derivative, u = 0 at both walls."""
    e = np.ones(N)
    return sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], format="csr") / h ** 2


def boundary_projector(N):
    d = np.zeros(N)
    d[0] = d[-1] = 1.0
    return sp.diags(d, 0, format="csr")


def d4_clamped(N, h):
    """5-point fourth derivative with v = v' = 0 at both walls (ghost point v_{-1} = v_{1}).
    Equals (D2_dirichlet)^2 + (2/h^4) * P_boundary: the clamped closure is a position-diagonal
    correction on the two near-wall points."""
    D2 = d2_dirichlet(N, h)
    return (D2 @ D2 + (2.0 / h ** 4) * boundary_projector(N)).tocsr()


def base_flow(flow, y):
    if flow == "couette":
        return y, np.ones_like(y), np.zeros_like(y)            # U, U', U''
    if flow == "poiseuille":
        return 1 - y ** 2, -2 * y, -2 * np.ones_like(y)
    raise ValueError(flow)


# ----------------------------------------------------------------------------- energy stability
def energy_operators(n, flow, beta):
    """Streamwise-independent (alpha = 0) energy stability.

    Unknowns x = (u, v) on the grid; w = i v'/beta from continuity.
      dissipation  D = <u,(beta^2 + L)u> + beta^-2 <v,(D^2 - beta^2)^2_clamped v>,   L = -D2 >= 0
      production   P = -int U' u v
      A(Re) = D/Re - P  =  D/Re + Pm,   Pm = [[0, U'/2], [U'/2, 0]]
    Energy stable  <=>  A(Re) > 0 on all fields.  Re_E(beta) = 1 / mu_max,  Pm x = mu D x.
    Returns sparse (Dmat, Pm) plus the pieces needed for the measurement analysis.
    """
    N, h, y = grid(n)
    I = sp.identity(N, format="csr")
    L = -d2_dirichlet(N, h)
    _, Up, _ = base_flow(flow, y)
    Du = beta ** 2 * I + L
    Dv = (d4_clamped(N, h) + 2 * beta ** 2 * L + beta ** 4 * I) / beta ** 2
    Dmat = sp.block_diag([Du, Dv], format="csr")
    S = sp.diags(Up / 2.0, 0)
    Pm = sp.bmat([[None, S], [S, None]], format="csr")
    return Dmat, Pm


def energy_ReE_beta(n, flow, beta, return_vec=False):
    Dmat, Pm = energy_operators(n, flow, beta)
    if Dmat.shape[0] <= 4096:
        mu, X = la.eigh(Pm.toarray(), Dmat.toarray(), subset_by_index=[Dmat.shape[0] - 1] * 2)
        mu, x = mu[0], X[:, 0]
    else:
        mu, X = spla.eigsh(Pm, k=1, M=Dmat.tocsc(), which="LA", tol=1e-12)
        mu, x = mu[0], X[:, 0]
    Re = 1.0 / mu
    if return_vec:
        return Re, x
    return Re


def energy_ReE(n, flow, bracket=(0.8, 3.5)):
    res = minimize_scalar(lambda b: energy_ReE_beta(n, flow, b), bounds=bracket,
                          method="bounded", options={"xatol": 1e-5})
    return res.fun, res.x


def energy_ground_state(n, flow, beta, Re):
    """Ground state of A(Re) at the critical point (eigenvalue 0 of the pencil):
    the mu_max eigenvector of (Pm, Dmat) with the sign of v flipped (u -> -u symmetry)."""
    Re_check, x = energy_ReE_beta(n, flow, beta, return_vec=True)
    N = 2 ** n
    x = x.copy()
    x[N:] *= -1.0
    x /= np.linalg.norm(x)
    return x


# ----------------------------------------------------------------------------- Orr-Sommerfeld
def os_operators(n, alpha, Re):
    """Plane Poiseuille, 2D modes:  A phi = c B phi,
       A = U (D^2 - a^2) - U'' - (i a Re)^-1 (D^2 - a^2)^2,   B = D^2 - a^2,  phi = phi' = 0 at walls.
    Instability <=> Im c > 0."""
    N, h, y = grid(n)
    I = sp.identity(N, format="csr")
    D2 = d2_dirichlet(N, h)
    U, Up, Upp = base_flow("poiseuille", y)
    B = (D2 - alpha ** 2 * I).tocsr()
    Lap2 = (d4_clamped(N, h) - 2 * alpha ** 2 * D2 + alpha ** 4 * I).tocsr()
    A = (sp.diags(U) @ B - sp.diags(Upp) - Lap2 / (1j * alpha * Re)).tocsc()
    return A, B.astype(complex).tocsc()


def os_least_stable(n, alpha, Re, sigma=0.26 + 0.0j, k=6, return_vec=False):
    A, B = os_operators(n, alpha, Re)
    lu = spla.splu((A - sigma * B).tocsc())
    op = spla.LinearOperator(A.shape, matvec=lambda x: lu.solve(B @ x), dtype=complex)
    theta, V = spla.eigs(op, k=k, which="LM", tol=1e-12)
    c = sigma + 1.0 / theta
    i = np.argmax(c.imag)
    if return_vec:
        return c[i], V[:, i]
    return c[i]


def os_Re_neutral(n, alpha, lo=3000.0, hi=6500.0):
    """Lower-branch neutral Reynolds number at fixed alpha (bracket grown gently upward so the
    search stays on the lower branch of the neutral curve)."""
    f = lambda Re: os_least_stable(n, alpha, Re).imag
    flo, fhi = f(lo), f(hi)
    while fhi < 0 and hi < 1e5:
        lo, flo = hi, fhi
        hi *= 1.1
        fhi = f(hi)
    if fhi < 0:
        return np.inf
    while flo > 0 and lo > 50:
        lo /= 2
        flo = f(lo)
    return brentq(f, lo, hi, xtol=1e-6, rtol=1e-10)


def os_Rec(n, bracket=(0.9, 1.15)):
    res = minimize_scalar(lambda a: os_Re_neutral(n, a), bounds=bracket,
                          method="bounded", options={"xatol": 1e-5})
    return res.fun, res.x


# ----------------------------------------------------------------------------- Pauli machinery
def pauli_coeffs(M):
    """Coefficients c_P of M = sum_P c_P P for a 2^m x 2^m matrix (qubit 0 = most significant).
    Returns array of shape (4,)*m with index order (I, X, Y, Z) per qubit."""
    M = np.asarray(M)
    m = int(round(np.log2(M.shape[0])))
    T = M.reshape((2,) * (2 * m)).astype(complex)
    # bring to (r0, c0, r1, c1, ...) ordering
    perm = [ax for q in range(m) for ax in (q, m + q)]
    T = T.transpose(perm)
    # per-qubit 2x2 -> Pauli coefficients
    W = np.zeros((4, 2, 2), dtype=complex)
    W[0] = [[0.5, 0], [0, 0.5]]          # I: (M00 + M11)/2
    W[1] = [[0, 0.5], [0.5, 0]]          # X: (M01 + M10)/2
    W[2] = [[0, 0.5j], [-0.5j, 0]]       # Y: i(M01 - M10)/2 -> pick W such that c = sum W_rc M_rc
    W[3] = [[0.5, 0], [0, -0.5]]         # Z: (M00 - M11)/2
    # c_Y = tr(Y M)/2 = (-i M10 + i M01)/2  => W[2][0][1] = i/2, W[2][1][0] = -i/2   (matches above)
    for q in range(m):
        # axes for qubit q are currently at positions (q, q+1) after previous contractions
        T = np.tensordot(W, T, axes=([1, 2], [q, q + 1]))
        T = np.moveaxis(T, 0, q)
    return T


def naive_shot_sigma(A, x, tol=1e-12):
    """Per-shot sigma for measuring <x|A|x> term by term (no grouping), optimal shot allocation:
    sigma = sum_{P != I} |c_P| sqrt(1 - <P>^2).  Returns (sigma, n_terms)."""
    A = np.asarray(A)
    m = int(round(np.log2(A.shape[0])))
    cA = pauli_coeffs(A).ravel()
    rho = np.outer(x, np.conj(x))
    expP = (2 ** m) * pauli_coeffs(rho).ravel().real
    mask = np.abs(cA) > tol * np.abs(cA).max()
    mask[0] = False                       # identity: no variance
    var = np.clip(1 - expP[mask] ** 2, 0, None)
    sigma = np.sum(np.abs(cA[mask]) * np.sqrt(var))
    n_terms = int(mask.sum()) + 1
    return sigma, n_terms


def dst1_matrix(N):
    k = np.arange(1, N + 1)
    return np.sqrt(2.0 / (N + 1)) * np.sin(np.pi * np.outer(k, k) / (N + 1))


def adapted_settings_energy(n, flow, beta, Re, x):
    """Basis-adapted estimator of <x|A|x>, A = Dmat/Re + Pm, three measurement settings:
       S1 strain:    position Z-basis, component qubit X-basis      -> value +-U'_j/2
       S2 boundary:  position Z-basis, component qubit Z-basis      -> 2/(h^4 Re beta^2) on the two
                     near-wall v points (clamped closure), else 0
       S3 viscous:   discrete sine transform on position, comp. Z   -> (beta^2+lam_k)/Re for u,
                     (lam_k+beta^2)^2/(Re beta^2) for v
    Returns dict with means and per-shot sigmas of each setting."""
    N, h, y = grid(n)
    _, Up, _ = base_flow(flow, y)
    u, v = x[:N], x[N:]
    out = {}
    # S1
    pp = np.abs(u + v) ** 2 / 2
    pm = np.abs(u - v) ** 2 / 2
    vals = np.concatenate([Up / 2, -Up / 2])
    probs = np.concatenate([pp, pm])
    mean = probs @ vals
    out["strain"] = (mean, np.sqrt(max(probs @ vals ** 2 - mean ** 2, 0)))
    # S2
    cb = 2.0 / (h ** 4 * Re * beta ** 2)
    p = np.abs(v[0]) ** 2 + np.abs(v[-1]) ** 2
    out["boundary"] = (cb * p, cb * np.sqrt(max(p * (1 - p), 0)))
    # S3
    S = dst1_matrix(N)
    uh, vh = S @ u, S @ v
    k = np.arange(1, N + 1)
    lam = (4.0 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
    vals = np.concatenate([(beta ** 2 + lam) / Re, (lam + beta ** 2) ** 2 / (Re * beta ** 2)])
    probs = np.concatenate([np.abs(uh) ** 2, np.abs(vh) ** 2])
    mean = probs @ vals
    out["viscous"] = (mean, np.sqrt(max(probs @ vals ** 2 - mean ** 2, 0)))
    return out


# ----------------------------------------------------------------------------- MPS / QTT ranks
def schmidt_ranks(x, tol=1e-6):
    """Bond dimension at every qubit cut such that the discarded weight is <= tol
    (state normalised). Qubit 0 = most significant."""
    x = np.asarray(x) / np.linalg.norm(x)
    m = int(round(np.log2(x.size)))
    ranks = []
    for k in range(1, m):
        s = np.linalg.svd(x.reshape(2 ** k, 2 ** (m - k)), compute_uv=False)
        w = np.cumsum((s ** 2)[::-1])[::-1]      # w[r] = sum_{i>=r} s_i^2
        r = int(np.searchsorted(-w, -tol))       # first r with tail weight <= tol
        ranks.append(max(r, 1))
    return ranks


def clamped_basis(N, h, extra=None):
    """Orthonormal eigenvectors (columns) of the clamped biharmonic D4c (+ optional extra operator),
    ascending eigenvalues, sign fixed so the first entry is positive (as for the sine basis)."""
    M = d4_clamped(N, h).toarray()
    if extra is not None:
        M = M + extra
    w, V = np.linalg.eigh(M)
    V = V * np.sign(V[0, :] + 1e-300)
    return w, V
