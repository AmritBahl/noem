"""Geometry helpers for the elastic single-hole FNO element (numpy only).

Boundary data convention: n_bc = 64 nodes around the patch outline, counter-clockwise from the
local lower-left corner, spacing 4L/n_bc. A boundary displacement vector g has 2*n_bc entries,
interleaved: g = [ux_0, uy_0, ux_1, uy_1, ...].
"""
import numpy as np


# ------------------------------------------------------------------ perimeter utilities
def perimeter_interp_matrix(s_query, L, n_bc):
    """Matrix P (len(s_query) x n_bc): piecewise-linear, periodic interpolation of the n_bc
    boundary-node values (nodes at s_k = k*4L/n_bc, counter-clockwise from (0,0))."""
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
    x = np.asarray(x)
    y = np.asarray(y)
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


def boundary_nodes(n_bc, L):
    """(n_bc, 2) coordinates of the boundary nodes in the local frame [0,L]^2."""
    s = np.arange(n_bc) * 4.0 * L / n_bc
    xy = np.empty((n_bc, 2))
    for k, sk in enumerate(s):
        if sk < L:
            xy[k] = (sk, 0.0)
        elif sk < 2 * L:
            xy[k] = (L, sk - L)
        elif sk < 3 * L:
            xy[k] = (L - (sk - 2 * L), L)
        else:
            xy[k] = (0.0, L - (sk - 3 * L))
    return xy


def coons_lift_matrix(N, L, n_bc):
    """Matrix A (N*N x n_bc): transfinite (Coons) interpolation of piecewise-linear boundary data
    into the square. Exact on the boundary. Apply to each displacement component separately."""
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
    cell_mask = cell_mask_from_nodes(node_mask)
    bubble = 16.0 * X * (L - X) * Y * (L - Y) / L ** 4
    return X, Y, node_mask, cell_mask, bubble


def cell_mask_from_nodes(node_mask):
    """A cell is active only if all four corners are valid (outside the hole)."""
    return node_mask[:-1, :-1] * node_mask[1:, :-1] * node_mask[:-1, 1:] * node_mask[1:, 1:]


# ------------------------------------------------------------------ rigid-body motions
def rigid_basis(n_bc, L):
    """R (2*n_bc, 3): x-translation, y-translation and infinitesimal rotation about the patch
    centre, sampled at the boundary nodes (interleaved dofs)."""
    xy = boundary_nodes(n_bc, L)
    c = L / 2
    R = np.zeros((2 * n_bc, 3))
    R[0::2, 0] = 1.0
    R[1::2, 1] = 1.0
    R[0::2, 2] = -(xy[:, 1] - c)
    R[1::2, 2] = xy[:, 0] - c
    return R


def rigid_projector(n_bc, L):
    """P = I - R (R^T R)^-1 R^T : removes rigid-body motion from boundary data."""
    R = rigid_basis(n_bc, L)
    return np.eye(2 * n_bc) - R @ np.linalg.solve(R.T @ R, R.T)


def rigid_lstsq(n_bc, L):
    """M (3, 2*n_bc) with a = M g the least-squares rigid-body coefficients of g."""
    R = rigid_basis(n_bc, L)
    return np.linalg.solve(R.T @ R, R.T)


def rigid_grid(N, L):
    """(3, 2, N, N): the three rigid-body motions evaluated on the grid."""
    t = np.linspace(0.0, L, N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    c = L / 2
    out = np.zeros((3, 2, N, N))
    out[0, 0] = 1.0
    out[1, 1] = 1.0
    out[2, 0] = -(Y - c)
    out[2, 1] = X - c
    return out


# ------------------------------------------------------------------ gradients on the grid
_G = 0.5 / np.sqrt(3.0)
GAUSS = [(0.5 - _G, 0.5 - _G), (0.5 + _G, 0.5 - _G), (0.5 - _G, 0.5 + _G), (0.5 + _G, 0.5 + _G)]


def cell_gradients(T, dx):
    """Gradient at cell centres of a (..., N, N) nodal field (bilinear element, 1 point)."""
    Tx = 0.5 * ((T[..., 1:, :-1] - T[..., :-1, :-1]) + (T[..., 1:, 1:] - T[..., :-1, 1:])) / dx
    Ty = 0.5 * ((T[..., :-1, 1:] - T[..., :-1, :-1]) + (T[..., 1:, 1:] - T[..., 1:, :-1])) / dx
    return Tx, Ty


def gauss_cell_gradients(T, dx):
    """Gradients of the bilinear interpolant at the 2x2 Gauss points of every cell.
    T: (..., N, N) nodal field (index [i, j] <-> x = i*dx, y = j*dx).
    Returns (Tx, Ty), each (..., 4, N-1, N-1). Full 2x2 integration has no hourglass modes."""
    T00, T10 = T[..., :-1, :-1], T[..., 1:, :-1]
    T01, T11 = T[..., :-1, 1:], T[..., 1:, 1:]
    xs, ys = [], []
    for a, b in GAUSS:
        xs.append(((1 - b) * (T10 - T00) + b * (T11 - T01)) / dx)
        ys.append(((1 - a) * (T01 - T00) + a * (T11 - T10)) / dx)
    if isinstance(T, np.ndarray):
        return np.stack(xs, -3), np.stack(ys, -3)
    import torch
    return torch.stack(xs, -3), torch.stack(ys, -3)
