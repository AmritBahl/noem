"""
FNO surrogate for the single-hole NOEM subdomain.

Subdomain: square [0, L]^2 (L = 0.8) with a circular, insulated hole of radius r
at its centre. Input: temperatures at the 64 boundary nodes used by NOEM
(spacing 0.05, counter-clockwise from the local lower-left corner).
Output: temperature on a uniform (N x N) grid of nodes, indexed T[i, j] with
x = i*dx, y = j*dx.

The map 64 BC values -> grid field is
    T = lift(g) + bubble(x, y) * scale * [FNO(features(g)) - FNO(features(0))]
so the Dirichlet data is satisfied exactly on the square boundary, and g = 0
gives T = 0 (important: the NOEM solver starts from T = 0 and takes the
Hessian there).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


from heat_transfer.fno.fno_geometry import (coons_lift_matrix, grid_geometry,
                                            cell_gradients)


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
    def __init__(self, in_ch, out_ch=1, width=48, modes=16, n_layers=4, padding=9):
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


class HoleFNO(nn.Module):
    """Wraps FNO2d with the geometry so that forward(g) maps (B, n_bc) -> (B, N, N)."""

    def __init__(self, N=81, L=0.8, r=0.15, n_bc=64, bc_scale=1.0,
                 width=48, modes=16, n_layers=4, padding=9):
        super().__init__()
        self.config = dict(N=N, L=L, r=r, n_bc=n_bc, bc_scale=bc_scale,
                           width=width, modes=modes, n_layers=n_layers, padding=padding)
        X, Y, node_mask, cell_mask, bubble = grid_geometry(N, L, r)
        f32 = lambda a: torch.tensor(a, dtype=torch.float32)
        self.register_buffer("A", f32(coons_lift_matrix(N, L, n_bc)))   # (N*N, n_bc)
        coords = np.stack([X / L, Y / L, node_mask, np.sqrt((X - L / 2) ** 2 + (Y - L / 2) ** 2) / L])
        self.register_buffer("coords", f32(coords)[None])               # (1, 4, N, N)
        self.register_buffer("bubble", f32(bubble))
        self.register_buffer("node_mask", f32(node_mask))
        self.register_buffer("cell_mask", f32(cell_mask))
        self.N, self.L, self.r, self.dx = N, L, r, L / (N - 1)
        self.bc_scale = bc_scale
        self.net = FNO2d(in_ch=5, out_ch=1, width=width, modes=modes, n_layers=n_layers, padding=padding)
        self._zero_response = None   # cached FNO(features(0)), valid only in eval mode

    def lift_bc(self, g):
        return (g @ self.A.T).view(-1, self.N, self.N)

    def _raw(self, lift_scaled):
        B = lift_scaled.shape[0]
        feats = torch.cat([lift_scaled[:, None], self.coords.expand(B, -1, -1, -1)], dim=1)
        return self.net(feats)[:, 0]

    def zero_response(self):
        if self.training or self._zero_response is None:
            z = self._raw(torch.zeros(1, self.N, self.N, device=self.A.device))
            if self.training:
                return z
            self._zero_response = z.detach()
        return self._zero_response

    def train(self, mode=True):
        self._zero_response = None
        return super().train(mode)

    def forward(self, g):
        """g: (B, n_bc) boundary temperatures (zero-mean recommended). Returns (B, N, N)."""
        lift = self.lift_bc(g)
        corr = self._raw(lift / self.bc_scale) - self.zero_response()
        return lift + self.bubble * corr * self.bc_scale

    def energy(self, T):
        """0.5 * int |grad T|^2 over the subdomain minus hole, for T of shape (B, N, N).
        Same normalisation idea as the DeepONet element: mean over active cells x true area."""
        Tx, Ty = cell_gradients(T, self.dx)
        dens = 0.5 * (Tx ** 2 + Ty ** 2) * self.cell_mask
        area = self.L ** 2 - np.pi * self.r ** 2
        return dens.sum(dim=(-2, -1)) / self.cell_mask.sum() * area


def load_hole_fno(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = HoleFNO(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
