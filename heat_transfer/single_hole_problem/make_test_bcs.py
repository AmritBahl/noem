"""
Create additional test boundary conditions for the single-hole problem.

Same format as bc1.npz / bc2.npz: temperatures on the LEFT and RIGHT edges of the
1.6 x 1.6 plate (17 nodes per edge, spacing 0.1); top and bottom are insulated.

Node ordering used by the solvers (see get_fourside_nodeid / meshing.py):
    right_T_BC[i] sits at y = 0.1 * i        (bottom -> top)
    left_T_BC[i]  sits at y = 1.6 - 0.1 * i  (top -> bottom)

None of these are used for training, so adding them does NOT require retraining.

Run from heat_transfer/ (numpy only):
    python single_hole_problem/make_test_bcs.py
"""
import numpy as np

H = 1.6
N = 17
y_right = np.linspace(0.0, H, N)
y_left = y_right[::-1]          # left edge is stored top -> bottom


def smooth_random(rng, n_modes=3, amp=1.5):
    """Random combination of a few low sine modes, scaled to peak |value| = amp."""
    a = rng.standard_normal(n_modes) / np.arange(1, n_modes + 1)
    ph = rng.uniform(0, 2 * np.pi, n_modes)
    f = lambda y: sum(a[k] * np.sin((k + 1) * np.pi * y / H + ph[k]) for k in range(n_modes))
    peak = np.abs(f(np.linspace(0, H, 400))).max()
    return lambda y: amp * f(y) / peak


def gauss(y, y0, w, a):
    return a * np.exp(-((y - y0) / w) ** 2)


def build():
    cases = {}

    # bc3: smooth random profiles, different on each edge
    rng = np.random.default_rng(3)
    fl, fr = smooth_random(rng), smooth_random(rng)
    cases["bc3"] = (fl(y_left), fr(y_right))

    # bc4: nonzero mean + tilt (left 2, right 0, plus a linear variation along y).
    # Patch-boundary temperatures then have a clearly nonzero mean, which exercises
    # the zero-mean shift in the elements.
    cases["bc4"] = (2.0 + 0.75 * (y_left - 0.8), 0.0 + 0.75 * (y_right - 0.8))

    # bc5: localised hot spot on the left (level with the hole), cold spot lower on the right
    cases["bc5"] = (gauss(y_left, 0.8, 0.15, 2.0), gauss(y_right, 0.4, 0.15, -1.5))

    # bc6: step on the left edge (+1 above mid-height, -1 below, 0 at the middle node), right edge 0
    cases["bc6"] = (np.sign(y_left - 0.8), np.zeros(N))
    return cases


if __name__ == "__main__":
    for tag, (left, right) in build().items():
        np.savez(f"single_hole_problem/{tag}.npz", left_T_BC=left, right_T_BC=right)
        print(f"{tag}: left range [{left.min():+.2f}, {left.max():+.2f}], "
              f"right range [{right.min():+.2f}, {right.max():+.2f}]")
