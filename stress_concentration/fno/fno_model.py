"""
FNO surrogate for the elastic single-hole NOEM subdomain.

Subdomain: square [0, L]^2 (L = 0.8) with a circular, traction-free hole of radius r at its centre.
Input : displacements (ux, uy) at the 64 boundary nodes used by NOEM (spacing 0.05, counter-clockwise
        from the local lower-left corner), flattened and interleaved: [ux_0, uy_0, ux_1, uy_1, ...].
Output: displacement on a uniform (N x N) grid, shape (B, 2, N, N), u[b, c, i, j] at x = i*dx, y = j*dx.

Rigid-body motion (2 translations + 1 small rotation) costs no energy and is handled exactly:
the model first projects it out of the input (g -> P g) and the network only predicts the
deformation. `rigid_field(g)` returns the removed rigid motion on the grid, so
    u_total = model(g) + model.rigid_field(g).
Because the projection sits inside forward(), E(g) and its derivatives (forces, stiffness) are
automatically insensitive to rigid motion.

The map (projected) BC -> grid field is
    u = lift(Pg) + bubble(x, y) * scale * [FNO(features(Pg)) - FNO(features(0))]
so the Dirichlet data is satisfied exactly on the square boundary and g = 0 gives u = 0.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stress_concentration.fem_solver.elasticity import plane_stress_D
from stress_concentration.fno.fno_geometry import (coons_lift_matrix, grid_geometry, gauss_cell_gradients,
                                                   rigid_projector, rigid_lstsq, rigid_grid)


# --------------------------------------------------------------------------
# FNO
# --------------------------------------------------------------------------
class SpectralConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, modes1, modes2):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_ch * out_ch)
        self.w1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = self.modes1, self.modes2
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.w1)
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.w2)
        return torch.fft.irfft2(out_ft, s=(H, W))


class FNO2d(nn.Module):
    def __init__(self, in_ch, out_ch=2, width=48, modes=16, n_layers=4, padding=9):
        super().__init__()
        self.padding = padding
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.spectral = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.pointwise = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.proj1 = nn.Conv2d(width, 128, 1)
        self.proj2 = nn.Conv2d(128, out_ch, 1)

    def forward(self, x):
        x = self.lift(x)
        x = F.pad(x, [0, self.padding, 0, self.padding])   # domain is not periodic
        for k, (sc, pw) in enumerate(zip(self.spectral, self.pointwise)):
            x = sc(x) + pw(x)
            if k < len(self.spectral) - 1:
                x = F.gelu(x)
        x = x[..., : x.shape[-2] - self.padding, : x.shape[-1] - self.padding]
        return self.proj2(F.gelu(self.proj1(x)))


class HoleFNOElastic(nn.Module):
    """Wraps FNO2d with the geometry so that forward(g) maps (B, 2*n_bc) -> (B, 2, N, N)."""

    def __init__(self, N=81, L=0.8, r=0.15, n_bc=64, nu=0.3, bc_scale=1.0,
                 width=48, modes=16, n_layers=4, padding=9):
        super().__init__()
        self.config = dict(N=N, L=L, r=r, n_bc=n_bc, nu=nu, bc_scale=bc_scale,
                           width=width, modes=modes, n_layers=n_layers, padding=padding)
        X, Y, node_mask, cell_mask, bubble = grid_geometry(N, L, r)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32)
        self.register_buffer("A", f32(coons_lift_matrix(N, L, n_bc)))        # (N*N, n_bc)
        coords = np.stack([X / L, Y / L, node_mask, np.sqrt((X - L / 2) ** 2 + (Y - L / 2) ** 2) / L])
        self.register_buffer("coords", f32(coords)[None])                    # (1, 4, N, N)
        self.register_buffer("bubble", f32(bubble))
        self.register_buffer("node_mask", f32(node_mask))
        self.register_buffer("cell_mask", f32(cell_mask))
        self.register_buffer("P", f32(rigid_projector(n_bc, L)))             # (2nb, 2nb), symmetric
        self.register_buffer("Mr", f32(rigid_lstsq(n_bc, L)))                # (3, 2nb)
        self.register_buffer("Rgrid", f32(rigid_grid(N, L)))                 # (3, 2, N, N)
        self.register_buffer("D", f32(plane_stress_D(1.0, nu)))              # (3, 3), E = 1
        self.n_bc, self.N, self.L, self.r, self.dx = n_bc, N, L, r, L / (N - 1)
        self.nu, self.bc_scale = nu, bc_scale
        self.net = FNO2d(in_ch=2 + 4, out_ch=2, width=width, modes=modes, n_layers=n_layers, padding=padding)
        self._zero_response = None   # cached FNO(features(0)), valid only in eval mode

    # -- boundary data ------------------------------------------------------
    def project(self, g):
        """Remove rigid-body motion from boundary data g (B, 2*n_bc)."""
        return g @ self.P.T

    def lift_bc(self, g):
        """Coons lift of (already projected) boundary data -> (B, 2, N, N)."""
        gg = g.view(g.shape[0], self.n_bc, 2)
        return torch.einsum("pn,bnc->bcp", self.A, gg).reshape(-1, 2, self.N, self.N)

    def rigid_field(self, g):
        """Rigid-body motion contained in g, on the grid: (B, 2, N, N)."""
        return torch.einsum("bk,kcij->bcij", g @ self.Mr.T, self.Rgrid)

    # -- network ------------------------------------------------------------
    def _raw(self, lift_scaled):
        B = lift_scaled.shape[0]
        feats = torch.cat([lift_scaled, self.coords.expand(B, -1, -1, -1)], dim=1)
        return self.net(feats)

    def zero_response(self):
        if self.training or self._zero_response is None:
            z = self._raw(torch.zeros(1, 2, self.N, self.N, device=self.A.device))
            if self.training:
                return z
            self._zero_response = z.detach()
        return self._zero_response

    def train(self, mode=True):
        self._zero_response = None
        return super().train(mode)

    def forward(self, g):
        """g: (B, 2*n_bc) boundary displacements. Returns the deformation part, (B, 2, N, N)."""
        lift = self.lift_bc(self.project(g))
        corr = self._raw(lift / self.bc_scale) - self.zero_response()
        return lift + self.bubble * corr * self.bc_scale

    # -- energy -------------------------------------------------------------
    def strains(self, u):
        """[exx, eyy, gamma_xy] at the 2x2 Gauss points of every cell: (B, 3, 4, N-1, N-1)."""
        gx, gy = gauss_cell_gradients(u, self.dx)                            # (B, 2, 4, n, n)
        return torch.stack([gx[:, 0], gy[:, 1], gy[:, 0] + gx[:, 1]], dim=1)

    def energy(self, u):
        """0.5 * int eps^T D eps over the subdomain minus hole (E = 1), u of shape (B, 2, N, N).
        Mean over active cells x true area (same normalisation idea as the heat-transfer element)."""
        e = self.strains(u)
        De = torch.einsum("cd,bdgij->bcgij", self.D, e)
        dens = 0.5 * (e * De).sum(1).mean(1)                                 # (B, n, n), mean over Gauss pts
        area = self.L ** 2 - np.pi * self.r ** 2
        return (dens * self.cell_mask).sum(dim=(-2, -1)) / self.cell_mask.sum() * area


def energy_hessian(f, x, chunk=32):
    """Hessian of a scalar function f at the 1-D tensor x, by batched reverse-over-reverse
    differentiation in chunks of rows (falls back to a plain loop if batching is unsupported)."""
    x = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f(x), x, create_graph=True)
    n = x.numel()
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    rows = []
    for s in range(0, n, chunk):
        V = eye[s:s + chunk]
        try:
            (h,) = torch.autograd.grad(g, x, grad_outputs=V, is_grads_batched=True, retain_graph=True)
        except RuntimeError:
            h = torch.stack([torch.autograd.grad(g, x, grad_outputs=v, retain_graph=True)[0] for v in V])
        rows.append(h.detach())
    H = torch.cat(rows)
    return 0.5 * (H + H.T)


def load_hole_fno(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = HoleFNOElastic(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
