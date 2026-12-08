"""
Three-way comparison on the single-hole heat conduction problem:

    reference FEM  (hole meshed finely)
    NOEM + DeepONet element   (deeponet.pth, from the original paper)
    NOEM + FNO element        (fno.pth, this project)

For each boundary condition (bc1, bc2) it solves all three, measures the
relative L2 error of each NOEM variant against the FEM reference (same metric
as visualization.plot_2d_diff_contourv2), and saves a figure and a table.

Run from heat_transfer/ (needs deeponet.pth and fno.pth in that folder):
    PYTHONPATH=.. python single_hole_problem/compare_all.py

Test cases: bc1, bc2 (from the original NOEM repo) and bc3-bc6 (make_test_bcs.py).
None of them are used in training.

Outputs (in single_hole_problem/results/):
    comparison_<tag>.png    fields and |error| maps for one boundary condition
    comparison_summary.png  bar chart of relative L2 error for all cases
    comparison_table.md     error / max error / solve time table
"""
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

import heat_transfer.fem_solver.fem_solver as fem_solver
import heat_transfer.fem_solver.don_solver as don_solver
from heat_transfer.fem_solver.element import don_element, fno_element
import heat_transfer.single_hole_problem.get_don_mesh as get_don_mesh
import heat_transfer.single_hole_problem.visualization as visualization
from heat_transfer.single_hole_problem.compare_results import get_fem_model, get_fourside_nodeid

OUT = "single_hole_problem//results//"

# Same geometry as compare_results.py / compare_results_fno.py
OUTER = 1.6          # plate is OUTER x OUTER
MESH = 0.1           # coarse mesh size (outside the neural element)
R = 0.15             # hole radius
MESH_CIRCLE = 0.01   # FEM reference mesh size at the hole
SUB = 0.8            # neural-element subdomain is SUB x SUB, centred on the hole
SUB_MESH = 0.05      # gives the 64 boundary nodes both networks expect
XC = YC = OUTER / 2

TESTS = {
    "bc1": "wavy profiles on both edges (original NOEM test)",
    "bc2": "left +1, right -1 (original NOEM test)",
    "bc3": "smooth random profiles",
    "bc4": "nonzero mean + tilt along y",
    "bc5": "localised hot spot left, cold spot right",
    "bc6": "step on left edge, right edge 0",
}


# ---------------------------------------------------------------- helpers
def to_grid(node, T, lo, hi, n=500):
    gx, gy = np.mgrid[lo:hi:complex(0, n), lo:hi:complex(0, n)]
    gz = griddata(node, np.ravel(T), (gx, gy), method="linear")
    return gx, gy, gz


def error_metrics(node_ref, T_ref, node_test, T_test):
    """Relative L2 error and max abs error vs the reference, on the same
    500x500 grid over [0.1, 1.5]^2 that plot_2d_diff_contourv2 uses.
    Returns (rel_L2, max_abs, gx, gy, abs_err_map_with_nan_in_hole)."""
    gx, gy, z_ref = to_grid(node_ref, T_ref, 0.1, OUTER - 0.1)
    _, _, z_test = to_grid(node_test, T_test, 0.1, OUTER - 0.1)
    z_ref = np.nan_to_num(z_ref)
    z_test = np.nan_to_num(z_test)
    hole = (gx - XC) ** 2 + (gy - YC) ** 2 <= R ** 2
    diff = np.abs(z_ref - z_test)
    diff[hole] = 0.0
    rel = np.linalg.norm(diff) / np.linalg.norm(np.where(hole, 0.0, z_ref))
    err_map = diff.copy()
    err_map[hole] = np.nan
    return rel, diff.max(), gx, gy, err_map


def field_map(node, T):
    gx, gy, gz = to_grid(node, T, 0.04, OUTER - 0.04)
    gz[(gx - XC) ** 2 + (gy - YC) ** 2 <= R ** 2] = np.nan
    return gx, gy, gz


# ---------------------------------------------------------------- one case
def run_case(bc_file):
    fem_node, fem_mesh, fem_outline = get_fem_model(mesh_size=MESH, width=OUTER, height=OUTER,
                                                    radius=R, mesh_size_circle=MESH_CIRCLE)
    nm_node, nm_mesh, nm_outline, nm_hole = get_don_mesh.generate_mesh(
        mesh_size=MESH, outer_width=OUTER, outer_height=OUTER,
        hole_width=SUB, hole_height=SUB, hole_x_center=XC, hole_y_center=YC,
        mesh_size_hole=SUB_MESH)

    n_side = int(OUTER / MESH)
    _, fem_right, _, fem_left = get_fourside_nodeid(fem_outline, n_side)
    _, nm_right, _, nm_left = get_fourside_nodeid(nm_outline, n_side)

    bc = np.load(bc_file)
    T_BC = np.concatenate((bc["left_T_BC"], bc["right_T_BC"]))
    q_nodeid, q_BC = [], []            # no flux BCs; plain lists work on every NumPy version
    T_nodeid_fem = np.concatenate((fem_left, fem_right))
    T_nodeid_nm = np.concatenate((nm_left, nm_right))

    t0 = time.perf_counter()
    fem_T = fem_solver.solver(node=fem_node, mesh=fem_mesh, T_BC=T_BC, T_nodeid=T_nodeid_fem,
                              q_BC=q_BC, q_nodeid=q_nodeid, k=1, element_type="tri3")
    t_fem = time.perf_counter() - t0

    results = {"FEM": dict(node=fem_node, T=fem_T, time=t_fem)}

    for name, element in [("NOEM-DeepONet", don_element), ("NOEM-FNO", fno_element)]:
        t0 = time.perf_counter()
        T = don_solver.one_solver(node=nm_node, mesh=nm_mesh, T_BC=T_BC, T_nodeid=T_nodeid_nm,
                                  q_BC=q_BC, q_nodeid=q_nodeid, T_oneBC_nodeid=nm_hole,
                                  don_element=element, k=1, element_type="tri3")
        dt = time.perf_counter() - t0

        # temperature inside the neural-element subdomain (the coarse mesh only covers outside it)
        T_hole_bc = T[nm_hole]
        if element is don_element:
            pts, vals = visualization.get_don_domain_results(
                net=don_element.DON_info.net, x_len=SUB, y_len=SUB, T_BC=T_hole_bc, r=R,
                don_visual_node_num=100, x0=XC - SUB / 2, y0=YC - SUB / 2, is_zeromean=True)
        else:
            pts, vals = fno_element.get_field(T_hole_bc)
            pts = pts + np.array([XC - SUB / 2, YC - SUB / 2])
        results[name] = dict(node=np.append(nm_node, pts, axis=0), T=np.append(T, vals), time=dt)

    ref = results["FEM"]
    for name in ("NOEM-DeepONet", "NOEM-FNO"):
        rel, mx, gx, gy, err_map = error_metrics(ref["node"], ref["T"],
                                                 results[name]["node"], results[name]["T"])
        results[name].update(rel=rel, max_abs=mx, err_map=err_map, gx=gx, gy=gy)
    return results


# ---------------------------------------------------------------- output
def make_figure(all_results, path):
    n = len(all_results)
    fig, axs = plt.subplots(n, 5, figsize=(22, 4.3 * n), squeeze=False, constrained_layout=True)
    titles = ["FEM (reference)", "NOEM-DeepONet", "NOEM-FNO", "|DeepONet - FEM|", "|FNO - FEM|"]
    for row, (tag, res) in enumerate(all_results.items()):
        maps = {k: field_map(res[k]["node"], res[k]["T"]) for k in ("FEM", "NOEM-DeepONet", "NOEM-FNO")}
        vmin = np.nanmin(maps["FEM"][2])
        vmax = np.nanmax(maps["FEM"][2])
        for col, k in enumerate(("FEM", "NOEM-DeepONet", "NOEM-FNO")):
            gx, gy, gz = maps[k]
            c = axs[row, col].contourf(gx, gy, gz, levels=np.linspace(vmin, vmax, 60),
                                       cmap="rainbow", extend="both")
            axs[row, col].set_title(f"{tag}: {titles[col]}")
        fig.colorbar(c, ax=axs[row, :3], shrink=0.85, label="T")

        emax = np.nanmax([np.nanmax(res["NOEM-DeepONet"]["err_map"]),
                          np.nanmax(res["NOEM-FNO"]["err_map"])])
        for col, k in [(3, "NOEM-DeepONet"), (4, "NOEM-FNO")]:
            e = res[k]
            c = axs[row, col].contourf(e["gx"], e["gy"], e["err_map"],
                                       levels=np.linspace(0, emax, 60), cmap="rainbow")
            axs[row, col].set_title(f"{tag}: {titles[col]}  (rel. L2 {100 * e['rel']:.2f}%)")
        fig.colorbar(c, ax=axs[row, 3:], shrink=0.85, label="|error|")
        for a in axs[row]:
            a.set_aspect("equal")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_table(all_results, path):
    lines = ["| BC | Method | Rel. L2 error vs FEM | Max abs error | Solve time (s) |",
             "|---|---|---|---|---|"]
    for tag, res in all_results.items():
        lines.append(f"| {tag} | FEM (reference) | - | - | {res['FEM']['time']:.2f} |")
        for k in ("NOEM-DeepONet", "NOEM-FNO"):
            e = res[k]
            lines.append(f"| {tag} | {k} | {100 * e['rel']:.2f}% | {e['max_abs']:.3e} | {e['time']:.2f} |")
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text + "\n")
    return text


def make_summary(all_results, path):
    tags = list(all_results)
    x = np.arange(len(tags))
    don = [100 * all_results[t]["NOEM-DeepONet"]["rel"] for t in tags]
    fno = [100 * all_results[t]["NOEM-FNO"]["rel"] for t in tags]
    fig, ax = plt.subplots(figsize=(1.9 * len(tags) + 2, 4.5))
    ax.bar(x - 0.2, don, 0.4, label="NOEM-DeepONet")
    ax.bar(x + 0.2, fno, 0.4, label="NOEM-FNO")
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel("Relative L2 error vs FEM (%)")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    don_element.DON_info.initialize(net_name="deeponet.pth", x_len=SUB, y_len=SUB, r=R,
                                    is_zeromean=True)
    fno_element.FNO_info.initialize(net_name="fno.pth", x_len=SUB, y_len=SUB, r=R,
                                    is_zeromean=True)
    all_results = {}
    for tag, desc in TESTS.items():
        print(f"\n===== {tag}: {desc} =====")
        all_results[tag] = run_case(f"single_hole_problem//{tag}.npz")
        make_figure({tag: all_results[tag]}, OUT + f"comparison_{tag}.png")

    make_summary(all_results, OUT + "comparison_summary.png")
    print("\n" + make_table(all_results, OUT + "comparison_table.md"))
    print("\nsaved per-case figures, comparison_summary.png and comparison_table.md in", OUT)


if __name__ == "__main__":
    main()
