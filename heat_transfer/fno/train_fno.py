"""
Train the single-hole FNO element.

Each step draws fresh random boundary conditions g (periodic Gaussian random
fields on the 64 NOEM boundary nodes, zero mean, random amplitude and length
scale) and builds the exact target T = g @ basis from fno_basis_data.npz.

Loss = relative L2 of T on nodes outside the hole
     + w_grad * relative L2 of grad T on active cells.
The gradient term matters because NOEM only ever uses the FNO through the
energy 0.5*int|grad T|^2 and its derivatives w.r.t. g.

Run from heat_transfer/:
    PYTHONPATH=.. python fno/train_fno.py --steps 20000 --device cuda
"""
import argparse
import numpy as np
import torch

from heat_transfer.fno.fno_model import HoleFNO
from heat_transfer.fno.fno_geometry import cell_gradients


def periodic_grf_sampler(n_bc, L, length_scales, rng):
    """Returns sample(batch) -> (batch, n_bc) zero-mean periodic GRF draws."""
    s = np.arange(n_bc) * 4 * L / n_bc
    P = 4 * L
    chols = []
    for ell in length_scales:
        d = np.abs(s[:, None] - s[None, :])
        C = np.exp(-2.0 * np.sin(np.pi * d / P) ** 2 / ell ** 2)
        w, V = np.linalg.eigh(C)
        chols.append(V * np.sqrt(np.clip(w, 0, None)))

    def sample(batch):
        out = np.empty((batch, n_bc))
        for b in range(batch):
            M = chols[rng.integers(len(chols))]
            g = M @ rng.standard_normal(n_bc)
            g -= g.mean()
            g *= rng.uniform(0.05, 2.0) / (np.abs(g).max() + 1e-12)
            out[b] = g
        return out
    return sample


def losses(model, g, basis, node_mask, cell_mask):
    T_true = torch.einsum("bk,kij->bij", g, basis)
    T_pred = model(g)
    dT = (T_pred - T_true) * node_mask
    l_T = (dT.flatten(1).norm(dim=1) / (T_true * node_mask).flatten(1).norm(dim=1).clamp_min(1e-8)).mean()
    gx_p, gy_p = cell_gradients(T_pred, model.dx)
    gx_t, gy_t = cell_gradients(T_true, model.dx)
    num = (((gx_p - gx_t) ** 2 + (gy_p - gy_t) ** 2) * cell_mask).sum(dim=(1, 2)).sqrt()
    den = ((gx_t ** 2 + gy_t ** 2) * cell_mask).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
    return l_T, (num / den).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="fno/fno_basis_data.npz")
    ap.add_argument("--out", default="fno.pth")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w_grad", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--modes", type=int, default=16)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d = np.load(args.data)
    L, r, n_bc, N = float(d["L"]), float(d["r"]), int(d["n_bc"]), int(d["N"])
    dev = args.device
    basis = torch.tensor(d["basis"], dtype=torch.float32, device=dev)
    node_mask = torch.tensor(d["node_mask"], dtype=torch.float32, device=dev)
    cell_mask = torch.tensor(d["cell_mask"], dtype=torch.float32, device=dev)

    sample = periodic_grf_sampler(n_bc, L, length_scales=[0.1, 0.2, 0.3, 0.5, 1.0], rng=rng)
    bc_scale = float(np.std(sample(2000)))

    model = HoleFNO(N=N, L=L, r=r, n_bc=n_bc, bc_scale=bc_scale,
                    width=args.width, modes=args.modes, n_layers=args.layers).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}  bc_scale={bc_scale:.3f}  device={dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)

    g_val = torch.tensor(sample(256), dtype=torch.float32, device=dev)
    for step in range(1, args.steps + 1):
        model.train()
        g = torch.tensor(sample(args.batch), dtype=torch.float32, device=dev)
        l_T, l_g = losses(model, g, basis, node_mask, cell_mask)
        loss = l_T + args.w_grad * l_g
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                v_T, v_g = losses(model, g_val, basis, node_mask, cell_mask)
            print(f"step {step:6d}  train T {l_T.item():.3e} grad {l_g.item():.3e} | "
                  f"val T {v_T.item():.3e} grad {v_g.item():.3e}")

    torch.save({"config": model.config, "state_dict": model.state_dict()}, args.out)
    print("saved", args.out)

    # ---- check the quantity NOEM actually uses: the condensed stiffness K = d2E/dg2
    model.eval()
    g0 = torch.zeros(n_bc, device=dev, requires_grad=True)
    K_fno = torch.autograd.functional.hessian(lambda g: model.energy(model(g[None]))[0], g0).cpu().numpy()
    for name in ["K_exact", "K_grid"]:
        K_ref = d[name]
        print(f"||K_fno - {name}|| / ||{name}|| = {np.linalg.norm(K_fno - K_ref) / np.linalg.norm(K_ref):.3e}")


if __name__ == "__main__":
    main()
