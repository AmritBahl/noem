"""
2-D linear elasticity (plane stress) with 3-node triangles (constant strain).

DOF ordering everywhere in this package: dof = 2*node + component (ux, uy interleaved).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def plane_stress_D(E, nu):
    return E / (1.0 - nu ** 2) * np.array([[1.0, nu, 0.0],
                                           [nu, 1.0, 0.0],
                                           [0.0, 0.0, 0.5 * (1.0 - nu)]])


def orient_ccw(nodes, tri):
    """Reorder each triangle so that it has positive area."""
    P = nodes[tri]
    det = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - \
          (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    tri = tri.copy()
    flip = det < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


def element_B(nodes, tri):
    """Strain-displacement matrices B (m, 3, 6) and areas (m,) of CST elements.
    strain = [exx, eyy, gamma_xy] = B @ [u1,v1,u2,v2,u3,v3]."""
    x, y = nodes[tri, 0], nodes[tri, 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    area = 0.5 * (x[:, 0] * (y[:, 1] - y[:, 2]) + x[:, 1] * (y[:, 2] - y[:, 0]) + x[:, 2] * (y[:, 0] - y[:, 1]))
    if np.any(area <= 0):
        raise ValueError("triangles must have positive area; call orient_ccw first")
    B = np.zeros((len(tri), 3, 6))
    B[:, 0, 0::2] = b
    B[:, 1, 1::2] = c
    B[:, 2, 0::2] = c
    B[:, 2, 1::2] = b
    B /= (2.0 * area)[:, None, None]
    return B, area


def element_dofs(tri):
    d = np.empty((len(tri), 6), dtype=np.int64)
    d[:, 0::2] = 2 * tri
    d[:, 1::2] = 2 * tri + 1
    return d


def assemble_K(nodes, tri, E, nu):
    """Global stiffness matrix (sparse CSR, unit thickness)."""
    B, area = element_B(nodes, tri)
    D = plane_stress_D(E, nu)
    Ke = area[:, None, None] * np.einsum("mji,jk,mkl->mil", B, D, B)     # (m, 6, 6)
    dofs = element_dofs(tri)
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    n = 2 * len(nodes)
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))


def solve_dirichlet(K, fixed_dofs, fixed_vals, f=None):
    """Solve K u = f with u[fixed_dofs] = fixed_vals (dofs not listed are free / traction-free)."""
    n = K.shape[0]
    f = np.zeros(n) if f is None else f
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    fixed_vals = np.asarray(fixed_vals, dtype=np.float64)
    free = np.setdiff1d(np.arange(n), fixed_dofs)
    u = np.zeros(n)
    u[fixed_dofs] = fixed_vals
    rhs = f[free] - K[free][:, fixed_dofs] @ fixed_vals
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return u


def element_stress(nodes, tri, u, E, nu):
    """Per-element stress [sxx, syy, sxy] (m, 3) and von Mises (plane stress) (m,).
    u: (n, 2) or flat (2n,)."""
    B, _ = element_B(nodes, tri)
    ue = np.asarray(u).reshape(-1)[element_dofs(tri)]
    eps = np.einsum("mij,mj->mi", B, ue)
    sig = eps @ plane_stress_D(E, nu).T
    return sig, von_mises(sig[:, 0], sig[:, 1], sig[:, 2])


def von_mises(sxx, syy, sxy):
    return np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3.0 * sxy ** 2)


def bc_to_dofs(left_ids, right_ids, left_u, right_u):
    """Turn (17, 2) displacement arrays for the left / right plate edges into
    (fixed_dofs, fixed_vals). NaN entries are traction-free (not constrained)."""
    dofs, vals = [], []
    for ids, U in ((left_ids, left_u), (right_ids, right_u)):
        U = np.asarray(U, dtype=float)
        for i, nid in enumerate(ids):
            for c in range(2):
                if not np.isnan(U[i, c]):
                    dofs.append(2 * int(nid) + c)
                    vals.append(U[i, c])
    return np.array(dofs, dtype=np.int64), np.array(vals)
