"""
gmsh meshes for the plate-with-hole problem.

plate_with_hole : the reference FEM mesh (circular hole meshed finely)
plate_with_patch: the NOEM mesh. The central square `patch` (which contains the hole) is NOT
                  meshed; its 64 boundary nodes are where the neural element is attached.

Both meshes put exactly n_edge = L/h + 1 = 17 nodes on every straight outer edge, so the same
(17, 2) boundary-condition arrays apply to both.
"""
import numpy as np
import gmsh
from scipy.spatial import cKDTree

from stress_concentration.fem_solver.elasticity import orient_ccw


def _extract():
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)[:, :2]
    etypes, _, enodes = gmsh.model.mesh.getElements(dim=2)
    tri = np.asarray(enodes[list(etypes).index(2)]).reshape(-1, 3)
    tag2idx = {t: i for i, t in enumerate(tags)}
    used = np.unique(tri)
    remap = {t: k for k, t in enumerate(used)}
    nodes = xyz[[tag2idx[t] for t in used]]
    tri = np.vectorize(remap.get)(tri)
    return nodes, orient_ccw(nodes, tri)


def _rect_lines(g, x0, y0, x1, y1, h, n_nodes):
    p = [g.addPoint(x0, y0, 0, h), g.addPoint(x1, y0, 0, h), g.addPoint(x1, y1, 0, h), g.addPoint(x0, y1, 0, h)]
    lines = [g.addLine(p[0], p[1]), g.addLine(p[1], p[2]), g.addLine(p[2], p[3]), g.addLine(p[3], p[0])]
    for l in lines:
        g.mesh.setTransfiniteCurve(l, n_nodes)
    return g.addCurveLoop(lines)


def plate_with_hole(L=1.6, r=0.15, h=0.1, h_circle=0.01):
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("plate")
    g = gmsh.model.geo
    outer = _rect_lines(g, 0, 0, L, L, h, int(round(L / h)) + 1)
    c = g.addPoint(L / 2, L / 2, 0, h_circle)
    a = g.addPoint(L / 2, L / 2 - r, 0, h_circle)
    b = g.addPoint(L / 2, L / 2 + r, 0, h_circle)
    hole = g.addCurveLoop([g.addCircleArc(a, c, b), g.addCircleArc(b, c, a)])
    g.addPlaneSurface([outer, hole])
    g.synchronize()
    gmsh.model.mesh.generate(2)
    nodes, tri = _extract()
    gmsh.finalize()
    return nodes, tri


def plate_with_patch(L=1.6, patch=0.8, h=0.1, h_patch=0.05):
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("noem_plate")
    g = gmsh.model.geo
    outer = _rect_lines(g, 0, 0, L, L, h, int(round(L / h)) + 1)
    lo, hi = (L - patch) / 2, (L + patch) / 2
    inner = _rect_lines(g, lo, lo, hi, hi, h_patch, int(round(patch / h_patch)) + 1)
    g.addPlaneSurface([outer, inner])
    g.synchronize()
    gmsh.model.mesh.generate(2)
    nodes, tri = _extract()
    gmsh.finalize()
    return nodes, tri


def _lookup(nodes, targets, tol=1e-7):
    d, idx = cKDTree(nodes).query(targets)
    if d.max() > tol:
        raise RuntimeError(f"expected mesh node not found (max distance {d.max():.2e})")
    return idx


def edge_nodes(nodes, L=1.6, n=17):
    """Node ids on the left and right plate edges, ordered bottom -> top (y = 0, 0.1, ..., L)."""
    y = np.linspace(0.0, L, n)
    left = _lookup(nodes, np.stack([np.zeros(n), y], 1))
    right = _lookup(nodes, np.stack([np.full(n, L), y], 1))
    return left, right


def patch_boundary_nodes(nodes, L=1.6, patch=0.8, n_bc=64):
    """The n_bc nodes on the patch outline, counter-clockwise starting at the lower-left corner
    (bottom edge left->right, right edge bottom->top, top edge right->left, left edge top->bottom).
    Same ordering as the FNO's boundary input."""
    lo, hi = (L - patch) / 2, (L + patch) / 2
    s = np.arange(n_bc) * 4 * patch / n_bc
    x = np.empty(n_bc)
    y = np.empty(n_bc)
    for k, sk in enumerate(s):
        if sk < patch:
            x[k], y[k] = lo + sk, lo
        elif sk < 2 * patch:
            x[k], y[k] = hi, lo + (sk - patch)
        elif sk < 3 * patch:
            x[k], y[k] = hi - (sk - 2 * patch), hi
        else:
            x[k], y[k] = lo, hi - (sk - 3 * patch)
    return _lookup(nodes, np.stack([x, y], 1))
