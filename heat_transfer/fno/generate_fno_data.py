"""
Generate training data for the single-hole FNO element.

Because steady heat conduction is linear in the boundary data, we only need
64 fine-mesh FEM solves: one per boundary node (unit value there, 0 elsewhere,
piecewise-linear in between, insulated hole). Any training sample is then
    T(g) = sum_k g_k * basis_k,
so train_fno.py can draw unlimited random boundary conditions for free.

Also saved: K_exact = U^T K U, the exact 64x64 condensed stiffness of the
subdomain. That is the "ground truth" for don_element.get_k / fno_element.get_k
and is handy for validating the trained operator.

Run from heat_transfer/ with the repo root on PYTHONPATH:
    cd heat_transfer && PYTHONPATH=.. python fno/generate_fno_data.py
"""
import gmsh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.tri as mtri

from heat_transfer.fno.fno_geometry import (perimeter_interp_matrix, perimeter_coordinate,
                                            grid_geometry, cell_gradients)

L, R, N_BC = 0.8, 0.15, 64          # must match the NOEM setup in compare_results.py
N_GRID = 81                          # FNO grid (dx = 0.01, every 5th boundary point is a NOEM node)
H_FINE, H_CIRCLE = 0.01, 0.004       # reference FEM mesh sizes
OUT = "fno/fno_basis_data.npz"


def fine_mesh(L, r, h, h_circ):
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("sub")
    g = gmsh.model.geo
    p = [g.addPoint(0, 0, 0, h), g.addPoint(L, 0, 0, h), g.addPoint(L, L, 0, h), g.addPoint(0, L, 0, h)]
    outer = g.addCurveLoop([g.addLine(p[0], p[1]), g.addLine(p[1], p[2]),
                            g.addLine(p[2], p[3]), g.addLine(p[3], p[0])])
    c = g.addPoint(L / 2, L / 2, 0, h_circ)
    a = g.addPoint(L / 2, L / 2 - r, 0, h_circ)
    b = g.addPoint(L / 2, L / 2 + r, 0, h_circ)
    hole = g.addCurveLoop([g.addCircleArc(a, c, b), g.addCircleArc(b, c, a)])
    g.addPlaneSurface([outer, hole])
    g.synchronize()
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)[:, :2]
    etypes, _, enodes = gmsh.model.mesh.getElements(dim=2)
    tri = np.asarray(enodes[list(etypes).index(2)]).reshape(-1, 3)
    gmsh.finalize()
    tag2idx = {t: i for i, t in enumerate(tags)}
    used = np.unique(tri)
    remap = {t: k for k, t in enumerate(used)}
    nodes = xyz[[tag2idx[t] for t in used]]
    tri = np.vectorize(remap.get)(tri)
    return nodes, tri


def p1_stiffness(nodes, tri):
    P = nodes[tri]                                         # (ne, 3, 2)
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    area = 0.5 * np.abs(det)
    # gradients of barycentric shape functions
    # J^{-T} with J = [d1 d2] (columns); grad N = J^{-T} grad_ref N
    JinvT = np.stack([np.stack([d2[:, 1], -d1[:, 1]], 1), np.stack([-d2[:, 0], d1[:, 0]], 1)], 1) / det[:, None, None]
    Gref = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    G = np.einsum("eij,jk->eik", JinvT, Gref)                # (ne, 2, 3)
    Ke = area[:, None, None] * np.einsum("eik,eil->ekl", G, G)
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()
    n = len(nodes)
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))


def main():
    nodes, tri = fine_mesh(L, R, H_FINE, H_CIRCLE)
    print(f"fine mesh: {len(nodes)} nodes, {len(tri)} triangles")
    K = p1_stiffness(nodes, tri)

    tol = 1e-9
    on_outer = (np.abs(nodes[:, 0]) < tol) | (np.abs(nodes[:, 0] - L) < tol) | \
               (np.abs(nodes[:, 1]) < tol) | (np.abs(nodes[:, 1] - L) < tol)
    b = np.where(on_outer)[0]
    i = np.where(~on_outer)[0]
    s = perimeter_coordinate(nodes[b, 0], nodes[b, 1], L)
    Ub = perimeter_interp_matrix(s, L, N_BC)               # (n_b, 64)

    U = np.zeros((len(nodes), N_BC))                       # basis solutions on the fine mesh
    U[b] = Ub
    lu = spla.splu(K[i][:, i].tocsc())
    U[i] = lu.solve(-(K[i][:, b] @ Ub))
    K_exact = U.T @ (K @ U)                                # exact condensed 64x64 stiffness
    K_exact = 0.5 * (K_exact + K_exact.T)

    # Interpolate each basis field to the FNO grid (exact for P1)
    X, Y, node_mask, cell_mask, _ = grid_geometry(N_GRID, L, R)
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tri)
    basis = np.zeros((N_BC, N_GRID, N_GRID))
    for k in range(N_BC):
        f = mtri.LinearTriInterpolator(triang, U[:, k])(X, Y)
        basis[k] = np.ma.filled(f, 0.0)
    basis *= node_mask                                     # zero inside the hole
    # grid points on the hole edge can fall a hair outside the polygonal mesh
    inside_mesh = mtri.LinearTriInterpolator(triang, np.ones(len(nodes)))(X, Y).mask
    bad = (node_mask > 0) & np.ma.getmaskarray(inside_mesh)
    node_mask = node_mask * (~bad)
    print(f"grid nodes outside hole: {int(node_mask.sum())}, dropped {int(bad.sum())} edge nodes")

    # Energy floor of the grid quadrature: condensed stiffness from the *grid* basis
    dx = L / (N_GRID - 1)
    Bx, By = cell_gradients(basis, dx)                     # (64, N-1, N-1)
    area = L ** 2 - np.pi * R ** 2
    w = cell_mask / cell_mask.sum() * area
    K_grid = np.einsum("kij,lij,ij->kl", Bx, Bx, w) + np.einsum("kij,lij,ij->kl", By, By, w)
    err = np.linalg.norm(K_grid - K_exact) / np.linalg.norm(K_exact)
    print(f"relative error of grid-quadrature stiffness vs exact: {err:.3e} "
          f"(floor for an FNO using this grid energy; mostly in node-scale BC modes)")

    np.savez(OUT, basis=basis.astype(np.float32), node_mask=node_mask, cell_mask=cell_mask,
             K_exact=K_exact, K_grid=K_grid, L=L, r=R, n_bc=N_BC, N=N_GRID)
    print("saved", OUT)


if __name__ == "__main__":
    main()
