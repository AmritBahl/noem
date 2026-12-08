"""
compare_results.py with the DeepONet element swapped for the FNO element.
Run from heat_transfer/ (same as the original):
    PYTHONPATH=.. python single_hole_problem/compare_results_fno.py
"""
import numpy as np
import matplotlib.pyplot as plt

import heat_transfer.fem_solver.fem_solver as fem_solver
import heat_transfer.fem_solver.don_solver as don_solver
from heat_transfer.fem_solver.element import fno_element
import heat_transfer.single_hole_problem.get_don_mesh as get_don_mesh
import heat_transfer.single_hole_problem.visualization as visualization
from heat_transfer.single_hole_problem.compare_results import get_fem_model, get_fourside_nodeid


def run(bc_file, tag, net_name="fno.pth"):
    outer_width = outer_height = 1.6
    outer_mesh_size = mesh_size = 0.1
    radius, mesh_size_circle = 0.15, 0.01
    sub_w = sub_h = 0.8
    x_c, y_c = outer_width / 2, outer_height / 2
    sub_mesh_size = 0.05                      # gives the 64 boundary nodes the FNO expects

    fno_element.FNO_info.initialize(net_name=net_name, x_len=sub_w, y_len=sub_h,
                                    r=radius, is_zeromean=True)

    fem_node, fem_mesh, fem_outline = get_fem_model(mesh_size=mesh_size, width=outer_width,
                                                    height=outer_height, radius=radius,
                                                    mesh_size_circle=mesh_size_circle)
    nm_node, nm_mesh, nm_outline, nm_hole = get_don_mesh.generate_mesh(
        mesh_size=outer_mesh_size, outer_width=outer_width, outer_height=outer_height,
        hole_width=sub_w, hole_height=sub_h, hole_x_center=x_c, hole_y_center=y_c,
        mesh_size_hole=sub_mesh_size)
    assert len(nm_hole) == fno_element.FNO_info.net.config["n_bc"], "subdomain boundary node count mismatch"

    n_side = int(outer_width / mesh_size)
    _, fem_right, _, fem_left = get_fourside_nodeid(fem_outline, n_side)
    _, nm_right, _, nm_left = get_fourside_nodeid(nm_outline, n_side)

    bc = np.load(bc_file)
    T_BC = np.concatenate((bc["left_T_BC"], bc["right_T_BC"]))
    # plain lists: fem_solver does `if q_BC:`, which raises on an empty array in NumPy >= 2.2
    q_nodeid, q_BC = [], []

    fem_T = fem_solver.solver(node=fem_node, mesh=fem_mesh, T_BC=T_BC,
                              T_nodeid=np.concatenate((fem_left, fem_right)),
                              q_BC=q_BC, q_nodeid=q_nodeid, k=1, element_type="tri3")
    print("FEM simulation done")

    # don_solver.one_solver only calls don_element.get_k / get_q, so the FNO element drops in.
    nm_T = don_solver.one_solver(node=nm_node, mesh=nm_mesh, T_BC=T_BC,
                                 T_nodeid=np.concatenate((nm_left, nm_right)),
                                 q_BC=q_BC, q_nodeid=q_nodeid, T_oneBC_nodeid=nm_hole,
                                 don_element=fno_element, k=1, element_type="tri3")
    print("NOEM (FNO) simulation done")

    pts, vals = fno_element.get_field(nm_T[nm_hole])
    pts = pts + np.array([x_c - sub_w / 2, y_c - sub_h / 2])
    all_pts = np.append(nm_node, pts, axis=0)
    all_T = np.append(nm_T, vals)

    out = "single_hole_problem//results//"
    visualization.plot_2d_contour(node=fem_node, results=fem_T, x0=x_c, y0=y_c, r=radius,
                                  figname=out + f"fem_results_{tag}.png", is_show=False)
    visualization.plot_2d_contour(node=all_pts, results=all_T, x0=x_c, y0=y_c, r=radius,
                                  figname=out + f"fno_results_{tag}.png", is_show=False)
    err = visualization.plot_2d_diff_contourv2(node1=fem_node, results1=fem_T, node2=all_pts, results2=all_T,
                                               x0=x_c, y0=y_c, r=radius,
                                               figname=out + f"fno_diff_results_{tag}.png", is_show=False)

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for ax, name in zip(axs, ["fem_results", "fno_results", "fno_diff_results"]):
        ax.imshow(plt.imread(out + f"{name}_{tag}.png"))
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out + f"combined_results_fno_{tag}.png")
    plt.close("all")
    return err


if __name__ == "__main__":
    run("single_hole_problem//bc1.npz", "bc1")
    run("single_hole_problem//bc2.npz", "bc2")
