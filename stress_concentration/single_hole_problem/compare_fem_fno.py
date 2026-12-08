"""
FEM vs NOEM (FNO element) on the plate with a hole under tension.

Three solutions per boundary condition:
    reference FEM      full plate, hole meshed finely
    NOEM (exact)       same coarse mesh as NOEM-FNO, but the patch is the exact condensed stiffness
                       (fno_basis_data.npz). Shows how much error comes from the NOEM framework itself
                       (coarse mesh outside the patch), as opposed to the learned element.
    NOEM (FNO)         the trained FNO element (fno.pth)

Metrics: relative L2 error of the displacement field over the plate, and of the von Mises stress inside
the patch (the stress concentration around the hole), both against the reference FEM. Patch stresses are
computed on the 81x81 FNO grid with the same operator for every method (FEM displacements are
interpolated to that grid), so the comparison is like for like.

Run from stress_concentration/ (needs fno.pth and fno/fno_basis_data.npz there):
    PYTHONPATH=.. python single_hole_problem/compare_fem_fno.py

Outputs in single_hole_problem/results/: comparison_<tag>.png, comparison_summary.png, comparison_table.md
"""
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from scipy.interpolate import griddata

from stress_concentration.fem_solver import meshing, elasticity, noem_solver
from stress_concentration.fem_solver.element import fno_element, exact_element
from stress_concentration.fno.fno_geometry import grid_geometry, cell_gradients
from stress_concentration.single_hole_problem.make_test_bcs import DESCRIPTIONS

OUT = "single_hole_problem/results/"
OUTER, R, SUB = 1.6, 0.15, 0.8
E, NU = 1.0, 0.3
XC = YC = OUTER / 2
OFF = (OUTER - SUB) / 2           # lower-left corner of the patch in plate coordinates
N_GRID = 81


# ---------------------------------------------------------------- helpers
def to_grid(node, values, lo, hi, n=400):
    gx, gy = np.mgrid[lo:hi:complex(0, n), lo:hi:complex(0, n)]
    return gx, gy, griddata(node, values, (gx, gy), method="linear")


def disp_error(node_ref, u_ref, node_test, u_test):
    """Relative L2 error of the displacement vector on a 400x400 grid over [0.1, 1.5]^2 minus the hole.
    Returns (rel_error, |du| map with NaN in the hole)."""
    ref, test = [], []
    for c in range(2):
        gx, gy, a = to_grid(node_ref, u_ref[:, c], 0.1, OUTER - 0.1)
        _, _, b = to_grid(node_test, u_test[:, c], 0.1, OUTER - 0.1)
        ref.append(np.nan_to_num(a))
        test.append(np.nan_to_num(b))
    ref, test = np.stack(ref), np.stack(test)
    hole = (gx - XC) ** 2 + (gy - YC) ** 2 <= R ** 2
    diff = np.sqrt(((ref - test) ** 2).sum(0))
    rel = np.linalg.norm(np.where(hole, 0, diff)) / np.linalg.norm(np.where(hole, 0, np.sqrt((ref ** 2).sum(0))))
    diff[hole] = np.nan
    return rel, gx, gy, diff


def magnitude_map(node, u):
    gx, gy, a = to_grid(node, u[:, 0], 0.04, OUTER - 0.04)
    _, _, b = to_grid(node, u[:, 1], 0.04, OUTER - 0.04)
    m = np.sqrt(a ** 2 + b ** 2)
    m[(gx - XC) ** 2 + (gy - YC) ** 2 <= R ** 2] = np.nan
    return gx, gy, m


def fem_patch_grid(nodes, tri, u):
    """Reference-FEM displacement interpolated onto the patch's 81x81 grid -> (N, N, 2)."""
    X, Y, node_mask, _, _ = grid_geometry(N_GRID, SUB, R)
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tri)
    out = np.zeros((N_GRID, N_GRID, 2))
    for c in range(2):
        f = mtri.LinearTriInterpolator(triang, u[:, c])(X + OFF, Y + OFF)
        out[..., c] = np.ma.filled(f, 0.0)
    return out * node_mask[..., None]


def patch_von_mises(ugrid):
    """Von Mises stress (plane stress) at the centres of the active grid cells, NaN elsewhere."""
    dx = SUB / (N_GRID - 1)
    _, _, _, cell_mask, _ = grid_geometry(N_GRID, SUB, R)
    ux_x, ux_y = cell_gradients(ugrid[..., 0], dx)
    uy_x, uy_y = cell_gradients(ugrid[..., 1], dx)
    D = elasticity.plane_stress_D(E, NU)
    sxx = D[0, 0] * ux_x + D[0, 1] * uy_y
    syy = D[1, 0] * ux_x + D[1, 1] * uy_y
    sxy = D[2, 2] * (ux_y + uy_x)
    vm = elasticity.von_mises(sxx, syy, sxy)
    return np.where(cell_mask > 0, vm, np.nan)


# ---------------------------------------------------------------- one case
def run_case(bc_file, ref, noem):
    nodes, tri, K_ref, (left, right) = ref
    nn, nt, (nl, nr), pb = noem
    bc = np.load(bc_file)
    L_u, R_u = bc["left_u_BC"], bc["right_u_BC"]

    t0 = time.perf_counter()
    fd, fv = elasticity.bc_to_dofs(left, right, L_u, R_u)
    u_ref = elasticity.solve_dirichlet(K_ref, fd, fv).reshape(-1, 2)
    t_ref = time.perf_counter() - t0

    fd2, fv2 = elasticity.bc_to_dofs(nl, nr, L_u, R_u)
    res = {"FEM": dict(node=nodes, u=u_ref, time=t_ref,
                       vm=patch_von_mises(fem_patch_grid(nodes, tri, u_ref)))}
    for name, element in [("NOEM-exact", exact_element), ("NOEM-FNO", fno_element)]:
        u, info = noem_solver.solve(nn, nt, E, NU, fd2, fv2, pb, element, verbose=False)
        g = u[pb].ravel()
        pts, uv = element.get_field(g)
        res[name] = dict(node=np.vstack([nn, pts + OFF]), u=np.vstack([u, uv]), time=info["time"],
                         iters=info["iterations"], converged=info["converged"],
                         vm=patch_von_mises(element.get_grid(g)))
    ref_vm = res["FEM"]["vm"]
    ok = ~np.isnan(ref_vm)
    for name in ("NOEM-exact", "NOEM-FNO"):
        e = res[name]
        e["u_err"], e["gx"], e["gy"], e["du"] = disp_error(nodes, u_ref, e["node"], e["u"])
        e["vm_err"] = np.linalg.norm((e["vm"] - ref_vm)[ok]) / np.linalg.norm(ref_vm[ok])
        e["peak_ratio"] = np.nanmax(e["vm"]) / np.nanmax(ref_vm)
    res["FEM"]["peak"] = np.nanmax(ref_vm)
    return res


# ---------------------------------------------------------------- output
def make_figure(tag, res, path):
    fig, axs = plt.subplots(2, 4, figsize=(21, 9), constrained_layout=True)
    names = ["FEM", "NOEM-exact", "NOEM-FNO"]
    titles = ["FEM (reference)", "NOEM, exact element", "NOEM, FNO element"]
    maps = {k: magnitude_map(res[k]["node"], res[k]["u"]) for k in names}
    vmax = np.nanmax(maps["FEM"][2])
    for col, k in enumerate(names):
        gx, gy, m = maps[k]
        c = axs[0, col].contourf(gx, gy, m, levels=np.linspace(0, vmax, 50), cmap="viridis", extend="max")
        axs[0, col].set_title(f"{tag}: |u|, {titles[col]}")
    fig.colorbar(c, ax=axs[0, :3], shrink=0.85, label="|u|")
    e = res["NOEM-FNO"]
    c = axs[0, 3].contourf(e["gx"], e["gy"], e["du"], levels=50, cmap="magma")
    axs[0, 3].set_title(f"|u_FNO - u_FEM|   (rel. L2 {100 * e['u_err']:.2f}%)")
    fig.colorbar(c, ax=axs[0, 3], shrink=0.85)

    edges = OFF + np.linspace(0, SUB, N_GRID)
    vmax = np.nanmax(res["FEM"]["vm"])
    for col, k in enumerate(names):
        c = axs[1, col].pcolormesh(edges, edges, res[k]["vm"].T, cmap="inferno", vmin=0, vmax=vmax)
        axs[1, col].set_title(f"{tag}: von Mises in patch, {titles[col]}")
    fig.colorbar(c, ax=axs[1, :3], shrink=0.85, label="von Mises stress")
    c = axs[1, 3].pcolormesh(edges, edges, np.abs(e["vm"] - res["FEM"]["vm"]).T, cmap="magma")
    axs[1, 3].set_title(f"|vM_FNO - vM_FEM|   (rel. L2 {100 * e['vm_err']:.2f}%)")
    fig.colorbar(c, ax=axs[1, 3], shrink=0.85)
    for a in axs.ravel():
        a.set_aspect("equal")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_summary(all_results, path):
    tags = list(all_results)
    x = np.arange(len(tags))
    fig, axs = plt.subplots(1, 2, figsize=(2.2 * len(tags) + 4, 4.5))
    for ax, key, title in [(axs[0], "u_err", "Displacement error vs FEM (%)"),
                           (axs[1], "vm_err", "von Mises error in patch vs FEM (%)")]:
        ax.bar(x - 0.2, [100 * all_results[t]["NOEM-exact"][key] for t in tags], 0.4, label="NOEM, exact element")
        ax.bar(x + 0.2, [100 * all_results[t]["NOEM-FNO"][key] for t in tags], 0.4, label="NOEM, FNO element")
        ax.set_xticks(x)
        ax.set_xticklabels(tags)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_table(all_results, path):
    lines = ["| BC | Method | Disp. error | von Mises error (patch) | Peak von Mises vs FEM | Newton its | Solve time (s) |",
             "|---|---|---|---|---|---|---|"]
    for tag, res in all_results.items():
        lines.append(f"| {tag} | FEM (reference) | - | - | {res['FEM']['peak']:.4f} | - | {res['FEM']['time']:.2f} |")
        for k in ("NOEM-exact", "NOEM-FNO"):
            e = res[k]
            its = f"{e['iters']}" + ("" if e["converged"] else " (not conv.)")
            lines.append(f"| {tag} | {k} | {100 * e['u_err']:.2f}% | {100 * e['vm_err']:.2f}% | "
                         f"{100 * e['peak_ratio']:.1f}% | {its} | {e['time']:.2f} |")
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    return text


def main():
    os.makedirs(OUT, exist_ok=True)
    exact_element.ExactInfo.initialize("fno/fno_basis_data.npz", E=E)
    fno_element.FNO_info.initialize("fno.pth", SUB, SUB, R, E=E, nu=NU)

    nodes, tri = meshing.plate_with_hole(OUTER, R)
    ref = (nodes, tri, elasticity.assemble_K(nodes, tri, E, NU), meshing.edge_nodes(nodes, OUTER))
    nn, nt = meshing.plate_with_patch(OUTER, SUB)
    noem = (nn, nt, meshing.edge_nodes(nn, OUTER), meshing.patch_boundary_nodes(nn, OUTER, SUB))

    all_results = {}
    for tag, desc in DESCRIPTIONS.items():
        print(f"\n===== {tag}: {desc} =====")
        all_results[tag] = run_case(f"single_hole_problem/{tag}.npz", ref, noem)
        make_figure(tag, all_results[tag], OUT + f"comparison_{tag}.png")
    make_summary(all_results, OUT + "comparison_summary.png")
    print("\n" + make_table(all_results, OUT + "comparison_table.md"))
    print("\nsaved figures and table in", OUT)


if __name__ == "__main__":
    main()
