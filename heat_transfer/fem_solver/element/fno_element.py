"""
FNO version of don_element.py. Same interface, so it can be passed straight to
don_solver.one_solver(..., don_element=fno_element):

    FNO_info.initialize(net_name, x_len, y_len, r, is_zeromean, device)
    get_q(T_BC) -> dE/dT_BC        (64,)
    get_k(T_BC) -> d2E/dT_BC2      (64, 64)

E(T_BC) = 0.5 * int_{subdomain \\ hole} |grad T|^2, where T is the FNO prediction
on its grid and the gradient is taken by finite differences on that grid
(instead of autograd w.r.t. trunk coordinates as in the DeepONet element).
"""
import numpy as np
import torch

from heat_transfer.fno.fno_model import load_hole_fno


class FNO_info:
    net = None
    x_len = 0.8
    y_len = 0.8
    r = 0.15
    is_zeromean = True
    device = "cpu"

    @staticmethod
    def initialize(net_name, x_len, y_len, r=0.15, is_zeromean=True, device="cpu"):
        FNO_info.net = load_hole_fno(net_name, device=device)
        FNO_info.device = device
        FNO_info.x_len, FNO_info.y_len, FNO_info.r = x_len, y_len, r
        FNO_info.is_zeromean = is_zeromean
        cfg = FNO_info.net.config
        if not (np.isclose(cfg["L"], x_len) and np.isclose(cfg["L"], y_len) and np.isclose(cfg["r"], r)):
            raise ValueError(f"FNO was trained for L={cfg['L']}, r={cfg['r']}, "
                             f"but the element is {x_len}x{y_len}, r={r}")


# Keep the DeepONet name available so code written against don_element still runs.
DON_info = FNO_info


def one_energy(T_BC):
    net = FNO_info.net
    T = net(T_BC.view(1, -1))
    return net.energy(T)[0]


def _prep(T_BC):
    T_BC = np.array(T_BC, dtype=np.float32)
    if FNO_info.is_zeromean:
        T_BC = T_BC - np.mean(T_BC)
    return torch.tensor(T_BC, dtype=torch.float32, requires_grad=True, device=FNO_info.device)


def get_q(T_BC):
    g = _prep(T_BC)
    q = torch.autograd.grad(one_energy(g), g)[0]
    return q.detach().cpu().numpy()


def get_k(T_BC):
    g = _prep(T_BC)
    K = torch.autograd.functional.hessian(one_energy, g)  # vectorize=True is faster if your torch supports vmap over FFTs
    return K.detach().cpu().numpy()


def get_field(T_BC):
    """Grid coordinates (local frame) and FNO temperature outside the hole, for plotting."""
    net = FNO_info.net
    T_BC = np.array(T_BC, dtype=np.float32)
    mean = float(np.mean(T_BC)) if FNO_info.is_zeromean else 0.0
    with torch.no_grad():
        T = net(torch.tensor(T_BC - mean, device=FNO_info.device)[None])[0].cpu().numpy() + mean
    t = np.linspace(0.0, net.L, net.N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    keep = net.node_mask.cpu().numpy() > 0
    return np.stack([X[keep], Y[keep]], axis=1), T[keep]
