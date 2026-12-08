"""
Generate training data for the elastic single-hole FNO element.

Linear elasticity is linear in the boundary displacements, so only 2*64 = 128 fine-mesh FEM solves
are needed: one per (boundary node, displacement component), unit value there and 0 elsewhere,
piecewise-linear in between, traction-free hole. Any training sample is then
    u(g) = sum_k g_k * basis_k          (g interleaved: ux_0, uy_0, ux_1, ...)
so train_fno.py can draw unlimited random boundary conditions for free.

Also saved: K_exact = U^T K U, the exact 128x128 condensed stiffness of the subdomain for E = 1
(the displacement field depends only on nu, and the stiffness scales with E). K_exact is the
"ground truth" for fno_element.get_k and is also used by exact_element.py.

Run from stress_concentration/ with the repo root on PYTHONPATH:
    cd stress_concentration && PYTHONPATH=.. python fno/generate_fno_data.py
"""
import numpy as np
import scipy.sparse.linalg as spla
import matplotlib.tri as mtri
import gmsh

from stress_concentration.fem_solver.elasticity import assemble_K, plane_stress_D, orient_ccw
from stress_concentration.fno.fno_geometry import (perimeter_interp_matrix, perimeter_coordinate,
                                                   grid_geometry, cell_mask_from_nodes,
                                                   cell_gradients, gauss_cell_gradients)

L, R, N_BC = 0.8, 0.15, 64          # patch size, hole radius, boundary nodes (spacing 0.05)
NU = 0.3                             # Poisson ratio the element is trained for (plane stress)
N_GRID = 81                          # FNO grid (dx = 0.01; every 5th boundary point is a NOEM node)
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
    return nodes, orient_ccw(nodes, tri)


def grid_stiffness(basis, cell_mask, dx, gauss=True):
    """Condensed stiffness (E = 1) from the grid basis fields, using the same quadrature as the
    FNO energy: K_kl = int eps_k^T D eps_l, mean over active cells x true area."""
    D = plane_stress_D(1.0, NU)
    area = L ** 2 - np.pi * R ** 2
    if gauss:
        gx, gy = gauss_cell_gradients(basis, dx)                       # (128, 2, 4, n, n)
        w = cell_mask / cell_mask.sum() * area * 0.25                  # per Gauss point
        eps = np.stack([gx[:, 0], gy[:, 1], gy[:, 0] + gx[:, 1]], 1)   # (128, 3, 4, n, n)
        De = np.einsum("cd,kdgij->kcgij", D, eps)
        return np.einsum("kcgij,lcgij,ij->kl", eps, De, w)
    gx, gy = cell_gradients(basis, dx)                                 # (128, 2, n, n)
    w = cell_mask / cell_mask.sum() * area
    eps = np.stack([gx[:, 0], gy[:, 1], gy[:, 0] + gx[:, 1]], 1)
    De = np.einsum("cd,kdij->kcij", D, eps)
    return np.einsum("kcij,lcij,ij->kl", eps, De, w)


def main():
    nodes, tri = fine_mesh(L, R, H_FINE, H_CIRCLE)
    n = len(nodes)
    print(f"fine mesh: {n} nodes, {len(tri)} triangles")
    K = assemble_K(nodes, tri, 1.0, NU)

    tol = 1e-9
    on_outer = (np.abs(nodes[:, 0]) < tol) | (np.abs(nodes[:, 0] - L) < tol) | \
               (np.abs(nodes[:, 1]) < tol) | (np.abs(nodes[:, 1] - L) < tol)
    bnode = np.where(on_outer)[0]
    s = perimeter_coordinate(nodes[bnode, 0], nodes[bnode, 1], L)
    Ub = perimeter_interp_matrix(s, L, N_BC)                       # (n_b, 64)

    bdof = np.stack([2 * bnode, 2 * bnode + 1], 1).ravel()
    idof = np.setdiff1d(np.arange(2 * n), bdof)
    # boundary displacement of every basis function: dof k = 2*node_bc + comp
    Gb = np.zeros((len(bdof), 2 * N_BC))
    Gb[0::2, 0::2] = Ub                                            # ux of boundary node <- ux_k
    Gb[1::2, 1::2] = Ub                                            # uy of boundary node <- uy_k

    U = np.zeros((2 * n, 2 * N_BC))
    U[bdof] = Gb
    lu = spla.splu(K[idof][:, idof].tocsc())
    U[idof] = lu.solve(-(K[idof][:, bdof] @ Gb))
    K_exact = U.T @ (K @ U)                                        # exact condensed 128x128 stiffness
    K_exact = 0.5 * (K_exact + K_exact.T)

    # Interpolate each basis field to the FNO grid (exact for P1)
    X, Y, node_mask, cell_mask, _ = grid_geometry(N_GRID, L, R)
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tri)
    basis = np.zeros((2 * N_BC, 2, N_GRID, N_GRID))
    for k in range(2 * N_BC):
        for c in range(2):
            f = mtri.LinearTriInterpolator(triang, U[c::2, k])(X, Y)
            basis[k, c] = np.ma.filled(f, 0.0)
    basis *= node_mask                                             # zero inside the hole
    # grid points on the hole edge can fall a hair outside the polygonal mesh: drop them
    inside = mtri.LinearTriInterpolator(triang, np.ones(n))(X, Y).mask
    bad = (node_mask > 0) & np.ma.getmaskarray(inside)
    node_mask = node_mask * (~bad)
    cell_mask = cell_mask_from_nodes(node_mask)
    print(f"grid nodes outside hole: {int(node_mask.sum())}, dropped {int(bad.sum())} edge nodes")

    # Energy floor of the grid quadrature (what an FNO that matches the basis fields can reach)
    dx = L / (N_GRID - 1)
    K_grid = grid_stiffness(basis, cell_mask, dx, gauss=True)
    K_grid_1pt = grid_stiffness(basis, cell_mask, dx, gauss=False)
    nrm = np.linalg.norm(K_exact)
    print(f"relative error of grid stiffness vs exact:  2x2 Gauss {np.linalg.norm(K_grid - K_exact) / nrm:.3e}"
          f"   |   1-point {np.linalg.norm(K_grid_1pt - K_exact) / nrm:.3e}")
    print("(the 2x2 Gauss value is the floor for an FNO using the grid energy in fno_model.py)")

    np.savez(OUT, basis=basis.astype(np.float32), node_mask=node_mask, cell_mask=cell_mask,
             K_exact=K_exact, K_grid=K_grid, L=L, r=R, n_bc=N_BC, N=N_GRID, nu=NU)
    print("saved", OUT)


if __name__ == "__main__":
    main()
