"""
Train the elastic single-hole FNO element.

Each step draws fresh random boundary displacement fields g on the 64 NOEM boundary nodes and builds
the exact target u = g_flex @ basis from fno_basis_data.npz (g_flex = g with rigid-body motion removed).
Samples are, with equal probability, (a) a periodic Gaussian random field per component,
(b) a random homogeneous deformation (affine field F (x - xc), which is what a far-field pull looks like
on the patch boundary) or (c) their sum. Peak amplitude is log-uniform in [0.01, 1].

Loss = relative L2 of u on nodes outside the hole
     + w_grad * relative L2 of the strain (exx, eyy, gamma_xy at the 2x2 Gauss points) on active cells.
NOEM only ever uses the FNO through the strain energy and its derivatives w.r.t. g, hence the strain term.

Run from stress_concentration/:
    PYTHONPATH=.. python fno/train_fno.py --steps 20000 --device cuda
"""
import argparse
import numpy as np
import torch

from stress_concentration.fno.fno_model import HoleFNOElastic, energy_hessian
from stress_concentration.fno.fno_geometry import boundary_nodes, rigid_projector

AMP_RANGE = (0.01, 1.0)


def bc_sampler(n_bc, L, length_scales, rng):
    """Returns sample(batch) -> (batch, 2*n_bc) interleaved boundary displacement draws."""
    s = np.arange(n_bc) * 4 * L / n_bc
    P = 4 * L
    chols = []
    for ell in length_scales:
        d = np.abs(s[:, None] - s[None, :])
        C = np.exp(-2.0 * np.sin(np.pi * d / P) ** 2 / ell ** 2)
        w, V = np.linalg.eigh(C)
        chols.append(V * np.sqrt(np.clip(w, 0, None)))
    xy = boundary_nodes(n_bc, L) - L / 2
    log_lo, log_hi = np.log10(AMP_RANGE[0]), np.log10(AMP_RANGE[1])

    def amp():
        return 10.0 ** rng.uniform(log_lo, log_hi)

    def sample(batch):
        out = np.empty((batch, 2 * n_bc))
        for b in range(batch):
            kind = rng.integers(3)
            g = np.zeros((n_bc, 2))
            if kind in (0, 2):
                M = chols[rng.integers(len(chols))]
                grf = M @ rng.standard_normal((n_bc, 2))
                grf -= grf.mean(0)
                g += grf * amp() / (np.abs(grf).max() + 1e-12)
            if kind in (1, 2):
                aff = xy @ rng.standard_normal((2, 2)).T
                g += aff * amp() / (np.abs(aff).max() + 1e-12)
            out[b] = g.reshape(-1)
        return out
    return sample


def losses(model, g, basis, node_mask, cell_mask):
    g_flex = model.project(g)
    u_true = torch.einsum("bk,kcij->bcij", g_flex, basis)
    u_pred = model(g)
    du = (u_pred - u_true) * node_mask
    l_u = (du.flatten(1).norm(dim=1) / (u_true * node_mask).flatten(1).norm(dim=1).clamp_min(1e-8)).mean()
    e_p, e_t = model.strains(u_pred), model.strains(u_true)                  # (B, 3, 4, n, n)
    num = (((e_p - e_t) ** 2).sum(1) * cell_mask).sum(dim=(1, 2, 3)).sqrt()
    den = ((e_t ** 2).sum(1) * cell_mask).sum(dim=(1, 2, 3)).sqrt().clamp_min(1e-8)
    return l_u, (num / den).mean()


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
    L, r, n_bc, N, nu = float(d["L"]), float(d["r"]), int(d["n_bc"]), int(d["N"]), float(d["nu"])
    dev = args.device
    basis = torch.tensor(d["basis"], dtype=torch.float32, device=dev)
    node_mask = torch.tensor(d["node_mask"], dtype=torch.float32, device=dev)
    cell_mask = torch.tensor(d["cell_mask"], dtype=torch.float32, device=dev)

    sample = bc_sampler(n_bc, L, length_scales=[0.1, 0.2, 0.3, 0.5, 1.0], rng=rng)
    P = rigid_projector(n_bc, L)
    bc_scale = float(np.std(sample(2000) @ P.T))

    model = HoleFNOElastic(N=N, L=L, r=r, n_bc=n_bc, nu=nu, bc_scale=bc_scale,
                           width=args.width, modes=args.modes, n_layers=args.layers).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}  bc_scale={bc_scale:.3f}  nu={nu}  device={dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)

    g_val = torch.tensor(sample(256), dtype=torch.float32, device=dev)
    for step in range(1, args.steps + 1):
        model.train()
        g = torch.tensor(sample(args.batch), dtype=torch.float32, device=dev)
        l_u, l_e = losses(model, g, basis, node_mask, cell_mask)
        loss = l_u + args.w_grad * l_e
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                v_u, v_e = losses(model, g_val, basis, node_mask, cell_mask)
            print(f"step {step:6d}  train u {l_u.item():.3e} strain {l_e.item():.3e} | "
                  f"val u {v_u.item():.3e} strain {v_e.item():.3e}")

    torch.save({"config": model.config, "state_dict": model.state_dict()}, args.out)
    print("saved", args.out)

    # ---- check the quantity NOEM actually uses: the condensed stiffness K = d2E/dg2 at g = 0
    model.eval()
    K_fno = energy_hessian(lambda g: model.energy(model(g[None]))[0],
                           torch.zeros(2 * n_bc, device=dev)).cpu().numpy()
    for name in ["K_exact", "K_grid"]:
        K_ref = d[name]
        print(f"||K_fno - {name}|| / ||{name}|| = {np.linalg.norm(K_fno - K_ref) / np.linalg.norm(K_ref):.3e}")


if __name__ == "__main__":
    main()
