"""
Reference "ideal" neural element: the exact condensed stiffness K_exact (from fine-mesh FEM of the
subdomain, saved by generate_fno_data.py) used as a linear element, with the interior field
reconstructed exactly from the 128 basis solutions. Same interface as fno_element.

It isolates the error of the NOEM *framework* (coarse mesh outside the patch, interface coupling)
from the error of the *learned* element: whatever the FNO element does worse than this one is
the FNO's fault.
"""
import numpy as np


class ExactInfo:
    K = None
    basis = None
    node_mask = None
    E = 1.0
    L = 0.8

    @staticmethod
    def initialize(data_path="fno/fno_basis_data.npz", E=1.0):
        d = np.load(data_path)
        ExactInfo.K = d["K_exact"]
        ExactInfo.basis = d["basis"].astype(np.float64)       # (128, 2, N, N)
        ExactInfo.node_mask = d["node_mask"]
        ExactInfo.L = float(d["L"])
        ExactInfo.E = E


def get_q(g):
    return ExactInfo.E * (ExactInfo.K @ np.asarray(g, dtype=np.float64))


def get_k(g):
    return ExactInfo.E * ExactInfo.K


def get_grid(g):
    u = np.einsum("k,kcij->ijc", np.asarray(g, dtype=np.float64), ExactInfo.basis)
    return u * ExactInfo.node_mask[..., None]


def get_field(g):
    N = ExactInfo.basis.shape[-1]
    t = np.linspace(0.0, ExactInfo.L, N)
    X, Y = np.meshgrid(t, t, indexing="ij")
    keep = ExactInfo.node_mask > 0
    return np.stack([X[keep], Y[keep]], axis=1), get_grid(g)[keep]
