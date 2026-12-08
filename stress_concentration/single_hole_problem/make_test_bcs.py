"""
Create the test boundary conditions bc1..bc5 for the plate-with-hole under tension.

Each .npz holds two (17, 2) arrays, left_u_BC and right_u_BC: the prescribed displacements (ux, uy)
of the 17 nodes on the left / right plate edge (y = 0, 0.1, ..., 1.6, bottom -> top). NaN means
that component is traction-free (not constrained). Top and bottom edges and the hole are traction-free.

Loads are dimensionless. The problem is linear, so the load scale is arbitrary; delta = 0.2 is chosen
so that the displacements on the patch boundary lie inside the amplitude range the FNO is trained on.
None of these cases are used in training.

Run from stress_concentration/ (numpy only):
    python single_hole_problem/make_test_bcs.py
"""
import numpy as np

H, N, DELTA = 1.6, 17, 0.2
y = np.linspace(0.0, H, N)
nan = np.nan


def case(left, right):
    return np.asarray(left, dtype=float), np.asarray(right, dtype=float)


def build():
    cases = {}

    # bc1: uniaxial pull, free lateral contraction (left edge rolls in y; one node pinned in y)
    left = np.full((N, 2), nan)
    left[:, 0] = 0.0
    left[N // 2, 1] = 0.0
    right = np.full((N, 2), nan)
    right[:, 0] = DELTA
    cases["bc1"] = case(left, right)

    # bc2: fixed grips, pulled: left (0, 0), right (delta, 0)
    left = np.zeros((N, 2))
    right = np.zeros((N, 2))
    right[:, 0] = DELTA
    cases["bc2"] = case(left, right)

    # bc3: pull plus shear: right edge (delta, 0.5 delta)
    right = np.zeros((N, 2))
    right[:, 0] = DELTA
    right[:, 1] = 0.5 * DELTA
    cases["bc3"] = case(np.zeros((N, 2)), right)

    # bc4: non-uniform pull: ux = delta (1 + 0.5 cos(pi (y - 0.8) / 0.8)), uy free
    right = np.full((N, 2), nan)
    right[:, 0] = DELTA * (1.0 + 0.5 * np.cos(np.pi * (y - H / 2) / (H / 2)))
    cases["bc4"] = case(np.zeros((N, 2)), right)

    # bc5: bending-like: ux = 2 delta (y - 0.8) / 0.8 on the right edge (tension above, compression below)
    right = np.full((N, 2), nan)
    right[:, 0] = 2.0 * DELTA * (y - H / 2) / (H / 2)
    cases["bc5"] = case(np.zeros((N, 2)), right)
    return cases


DESCRIPTIONS = {
    "bc1": "uniaxial pull, free contraction",
    "bc2": "fixed grips, pulled",
    "bc3": "pull + shear on right edge",
    "bc4": "non-uniform pull (cosine bump)",
    "bc5": "bending-like right-edge displacement",
}

if __name__ == "__main__":
    for tag, (left, right) in build().items():
        np.savez(f"single_hole_problem/{tag}.npz", left_u_BC=left, right_u_BC=right)
        print(f"{tag}: {DESCRIPTIONS[tag]}")
