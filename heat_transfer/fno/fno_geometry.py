"""Geometry helpers for the single-hole FNO element (numpy only)."""
import numpy as np


# --------------------------------------------------------------------------
def perimeter_interp_matrix(s_query, L, n_bc):
    """Matrix P (len(s_query) x n_bc): piecewise-linear, periodic interpolation of
    the n_bc boundary-node values, nodes at s_k = k * 4L / n_bc along the
    counter-clockwise perimeter starting at (0, 0)."""
    perim = 4.0 * L
    h = perim / n_bc
    s = np.mod(np.asarray(s_query, dtype=np.float64), perim)
    k0 = np.floor(s / h + 1e-12).astype(int) % n_bc
    w = s / h - np.floor(s / h + 1e-12)
    k1 = (k0 + 1) % n_bc
    P = np.zeros((len(s), n_bc))
    P[np.arange(len(s)), k0] += 1.0 - w
    P[np.arange(len(s)), k1] += w
    return P


def perimeter_coordinate(x, y, L, tol=1e-9):
    """Counter-clockwise arc length s of boundary points of [0,L]^2."""
    x = np.asarray(x); y = np.asarray(y)
    s = np.full(x.shape, np.nan)
    bottom = np.abs(y) < tol
    right = (np.abs(x - L) < tol) & ~bottom
    top = (np.abs(y - L) < tol) & ~right
    left = (np.abs(x) < tol) & ~bottom & ~top
    s[bottom] = x[bottom]
    s[right] = L + y[right]
    s[top] = 2 * L + (L - x[top])
    s[left] = 3 * L + (L - y[left])
    return s


def coons_lift_matrix(N, L, n_bc):
    """Matrix A (N*N x n_bc): transfinite (Coons) interpolation of the
    piecewise-linear boundary data into the square. Exact on the boundary."""
    t = np.linspace(0.0, L, N)
    Pb = perimeter_interp_matrix(t, L, n_bc)               # bottom, y=0
    Pr = perimeter_interp_matrix(L + t, L, n_bc)           # right,  x=L
    Pt = perimeter_interp_matrix(3 * L - t, L, n_bc)       # top,    y=L
    Pl = perimeter_interp_matrix(4 * L - t, L, n_bc)       # left,   x=0
    xi = t / L
    A = np.zeros((N, N, n_bc))
    for i in range(N):
        for j in range(N):
            a, b = xi[i], xi[j]
            A[i, j] = ((1 - a) * Pl[j] + a * Pr[j] + (1 - b) * Pb[i] + b * Pt[i]
                       - ((1 - a) * (1 - b) * Pb[0] + a * (1 - b) * Pb[-1]
                          + (1 - a) * b * Pt[0] + a * b * Pt[-1]))
    return A.reshape(N * N, n_bc)


def grid_geometry(N, L, r):
    t = np.linspace(0.0, L, N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    c = L / 2
    node_mask = ((X - c) ** 2 + (Y - c) ** 2 >= r ** 2).astype(np.float64)
    # A cell is active only if all four corners lie outside the hole, so the
    # energy never touches unconstrained nodes inside the hole.
    cell_mask = node_mask[:-1, :-1] * node_mask[1:, :-1] * node_mask[:-1, 1:] * node_mask[1:, 1:]
    bubble = 16.0 * X * (L - X) * Y * (L - Y) / L ** 4
    return X, Y, node_mask, cell_mask, bubble


def cell_gradients(T, dx):
    """Gradient at cell centres of a (..., N, N) nodal field (bilinear element)."""
    Tx = 0.5 * ((T[..., 1:, :-1] - T[..., :-1, :-1]) + (T[..., 1:, 1:] - T[..., :-1, 1:])) / dx
    Ty = 0.5 * ((T[..., :-1, 1:] - T[..., :-1, :-1]) + (T[..., 1:, 1:] - T[..., 1:, :-1])) / dx
    return Tx, Ty
