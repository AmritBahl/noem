"""
FNO neural element for linear elasticity. Interface used by noem_solver.solve:

    FNO_info.initialize(net_name, x_len, y_len, r, E, nu, device)
    get_q(g) -> dE/dg          (128,)      internal nodal forces
    get_k(g) -> d2E/dg2        (128, 128)  tangent stiffness
    get_grid(g) -> (N, N, 2)   displacement on the FNO grid (rigid motion included, 0 in the hole)
    get_field(g) -> (points, u) grid points outside the hole (local frame) and displacements there

g are the displacements of the 64 patch-boundary nodes, interleaved [ux_0, uy_0, ux_1, ...].
E(g) is the energy of the unit-modulus (E = 1) model; the element scales it by E.
Rigid-body motion is projected out inside the model, so forces and stiffness ignore it exactly.
"""
import numpy as np
import torch

from stress_concentration.fno.fno_model import load_hole_fno, energy_hessian


class FNO_info:
    net = None
    x_len = 0.8
    y_len = 0.8
    r = 0.15
    E = 1.0
    nu = 0.3
    device = "cpu"

    @staticmethod
    def initialize(net_name, x_len=0.8, y_len=0.8, r=0.15, E=1.0, nu=0.3, device="cpu"):
        FNO_info.net = load_hole_fno(net_name, device=device)
        FNO_info.device = device
        FNO_info.x_len, FNO_info.y_len, FNO_info.r = x_len, y_len, r
        FNO_info.E, FNO_info.nu = E, nu
        cfg = FNO_info.net.config
        if not (np.isclose(cfg["L"], x_len) and np.isclose(cfg["L"], y_len) and np.isclose(cfg["r"], r)):
            raise ValueError(f"FNO was trained for L={cfg['L']}, r={cfg['r']}, "
                             f"but the element is {x_len}x{y_len}, r={r}")
        if not np.isclose(cfg["nu"], nu):
            raise ValueError(f"FNO was trained for nu={cfg['nu']}, but nu={nu} was requested "
                             f"(the displacement field depends on nu; only E is a free scale)")


def _energy(g):
    net = FNO_info.net
    return net.energy(net(g.view(1, -1)))[0]


def _tensor(g, requires_grad=False):
    return torch.tensor(np.asarray(g, dtype=np.float32), requires_grad=requires_grad, device=FNO_info.device)


def get_q(g):
    x = _tensor(g, True)
    q = torch.autograd.grad(_energy(x), x)[0]
    return FNO_info.E * q.detach().cpu().numpy().astype(np.float64)


def get_k(g):
    K = energy_hessian(_energy, _tensor(g))
    return FNO_info.E * K.cpu().numpy().astype(np.float64)


def get_grid(g):
    net = FNO_info.net
    x = _tensor(g)[None]
    with torch.no_grad():
        u = net(x) + net.rigid_field(x)
    return u[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)          # (N, N, 2)


def get_field(g):
    net = FNO_info.net
    u = get_grid(g)
    t = np.linspace(0.0, net.L, net.N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    keep = net.node_mask.cpu().numpy() > 0
    return np.stack([X[keep], Y[keep]], axis=1), u[keep]
