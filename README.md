# FNO-EM: a Fourier-neural-operator element for the Neural-Operator Element Method

**CEE 292 course project.** This repository is a fork of [lu-group/noem](https://github.com/lu-group/noem),
the code for the paper *Neural-operator element method: Efficient and scalable finite element method
enabled by reusable neural operators* (Ouyang, Shin, Liu, Lu; Nature Computational Science, 2026).

In NOEM, a region of the mesh that is expensive to resolve (here, a square patch around a hole) is replaced by
one **neural element**: a neural operator that maps the patch's boundary values to the field inside, with
element forces and stiffness obtained by differentiating its energy. The paper uses a **DeepONet** for this.

**Our contribution:**

1. **A Fourier Neural Operator (FNO) element** as a drop-in replacement for the DeepONet element, applied to
   the paper's single-hole heat-conduction problem and compared against the paper's DeepONet element and a
   fine-mesh FEM reference (`heat_transfer/fno/`).
2. **A new problem, stress concentration** (`stress_concentration/`): linear elasticity of a plate with a hole
   under tension, solved with an FNO element. The released NOEM code contains no elasticity example, so the
   elasticity FEM, the NOEM solver, the element and the training pipeline are new.

## What comes from the paper's repository, and what we wrote

| Component | Source |
|---|---|
| NOEM idea: neural element energy, forces `q = dE/dg`, stiffness `K = d²E/dg²`, Newton-type solve | **Paper / upstream** |
| Heat-transfer single-hole problem, meshes, boundary conditions `bc1`, `bc2` (`heat_transfer/single_hole_problem/`) | **Paper / upstream** |
| Heat DeepONet element, its trained weights (`deeponet.pth`), solver (`don_solver.py`), baseline comparison (`compare_results.py`) | **Paper / upstream** (used unchanged, as the baseline) |
| Everything else in `darcy_flow/`, `multiscale_1d_problem/`, `pedagogical_example/`, `convexity_test/`, `uq_test/`, `data_driven_training/`, `util/`, `src/` | **Paper / upstream**, not used in this project |
| FNO model with exact Dirichlet enforcement (Coons lift and bubble function) | **Ours** (`heat_transfer/fno/fno_model.py`, `fno_geometry.py`) |
| Training-data generation by superposition of 64 fine-mesh FEM basis solutions | **Ours** (`heat_transfer/fno/generate_fno_data.py`) |
| FNO training (random periodic boundary data, temperature and gradient loss) | **Ours** (`heat_transfer/fno/train_fno.py`) |
| FNO element with the same interface as the DeepONet element (energy by finite differences on the grid) | **Ours** (`heat_transfer/fem_solver/element/fno_element.py`) |
| FNO comparison scripts, extra test boundary conditions `bc3`–`bc6`, three-way comparison table and figures | **Ours** (`compare_results_fno.py`, `compare_all.py`, `make_test_bcs.py`) |
| Stress-concentration problem: plane-stress FEM, gmsh meshing, NOEM solver for elasticity, FNO element, rigid-body handling, data generation, training, test cases, comparison | **Ours**, all of `stress_concentration/` (written for this project, following the structure of the heat example) |
| Colab notebooks | **Ours** |

### Changes to upstream files

Only two one-line compatibility fixes, needed for current NumPy and PyTorch:

- `heat_transfer/fem_solver/fem_solver.py`: `if q_BC:` → `if len(q_BC):` (an empty NumPy array is no longer allowed as a condition).
- `heat_transfer/fem_solver/element/don_element.py`: `torch.load(..., weights_only=False)` (PyTorch ≥ 2.6 refuses to unpickle the saved DeepONet model by default).

## Part 1: heat conduction with an FNO element (`heat_transfer/`)

A 1.6 × 1.6 plate with a hole (r = 0.15); the central 0.8 × 0.8 patch is the neural element, with temperature
prescribed on the left and right plate edges.

How the FNO element works:

- **Input / output:** the 64 temperatures on the patch boundary → temperature on an 81 × 81 grid.
- **Exact boundary values:** `T = lift(g) + bubble(x, y) · [FNO(g) − FNO(0)]`, so the Dirichlet data is satisfied
  exactly and `g = 0` gives `T = 0`.
- **Training data:** heat conduction is linear in the boundary data, so 64 fine-mesh FEM solves (one unit boundary
  node each) give every training target as `T = g @ basis`. Random smooth boundary data is generated on the fly.
- **Loss:** relative L2 of temperature plus relative L2 of its gradient, because NOEM uses the element only through
  its energy and derivatives.
- **Energy:** `E = ½ ∫ |∇T|²` by finite differences on the grid; `q` and `K` come from autograd.

**Training boundary conditions (heat).** The network never sees plate-level loading cases; it is trained on
boundary data for the *patch outline* (the 64 boundary-node temperatures `g`), drawn fresh at every step:

| Property | Value |
|---|---|
| Distribution | zero-mean periodic Gaussian random field around the patch perimeter, kernel `exp(-2 sin²(πd/P) / ℓ²)` with period `P = 4L = 3.2` |
| Length scale ℓ | chosen at random per sample from {0.1, 0.2, 0.3, 0.5, 1.0} |
| Amplitude | peak `|g|` drawn uniformly from [0.05, 2.0] |
| Targets | exact: `T = g @ basis`, from the 64 fine-mesh FEM unit solutions |
| Volume | batch of 32 new samples per step, 20,000 steps (about 640,000 samples, none stored) |
| Validation | 256 fixed samples from the same distribution (used only to monitor overfitting) |

**Test boundary conditions (heat).** These are plate-level loadings: temperatures prescribed on the **left and right
edges** of the 1.6 × 1.6 plate (17 nodes per edge, spacing 0.1), with the top and bottom edges insulated. None are
used in training, and the patch-boundary values the element sees during the solve are not drawn from the training
distribution; they come out of the global solution.

| Case | Left edge | Right edge | Source |
|---|---|---|---|
| bc1 | wavy profile, values in about [−1.6, 0.4] | wavy profile, values in about [−0.7, 1.7] | paper's repo |
| bc2 | +1 (constant) | −1 (constant) | paper's repo |
| bc3 | smooth random: three low sine modes, peak 1.5 (seed 3) | a different smooth random profile of the same kind | ours |
| bc4 | 2.0 + 0.75 (y − 0.8) (nonzero mean, tilted) | 0.0 + 0.75 (y − 0.8) | ours |
| bc5 | Gaussian hot spot, peak +2.0 at y = 0.8, width 0.15 | Gaussian cold spot, peak −1.5 at y = 0.4, width 0.15 | ours |
| bc6 | step: +1 above y = 0.8, −1 below, 0 at the middle node | 0 | ours |

Result against the fine-mesh FEM reference (relative L2 error of the temperature field):

| BC | NOEM, DeepONet (paper) | NOEM, FNO (ours) |
|---|---|---|
| bc1 (wavy edges) | 1.90% | 4.34% |
| bc2 (left +1, right −1) | 0.78% | 0.16% |
| bc3–bc6 (our added cases) | *see `heat_transfer/single_hole_problem/results/comparison_table.md`* | |

Neither element is better across the board. The FNO's solve is also slower (about 24 s vs 1–2 s per case) because
each Newton iteration needs a 64 × 64 Hessian through the FFT layers. Errors are measured against a fine-mesh FEM
solution, which is itself a discretization, and the numbers come from single runs.

## Part 2: stress concentration (`stress_concentration/`)

A plate with a hole under tension: plane stress, E = 1, ν = 0.3, with the same 1.6 × 1.6 plate and 0.8 × 0.8 patch.
The element maps the 128 boundary displacements (ux, uy at 64 nodes) to the displacement field on the grid. See
[`stress_concentration/README.md`](stress_concentration/README.md) for the full design. The main points:

- Rigid-body motion (two translations and one rotation) is projected out of the input and added back exactly, so
  the element's forces and stiffness annihilate it.
- 2 × 2 Gauss integration of the strain energy on the grid (one point has hourglass modes and a 6.0% stiffness floor
  versus 2.1% with Gauss).
- Training boundary data mixes random smooth fields with random uniform-deformation fields, which is what a far-field
  pull looks like on the patch outline.
- The comparison includes **NOEM with the exact element** (the exact condensed stiffness used as a linear element). It
  matches the full FEM to 0.07–0.16% in displacement, which validates our NOEM assembly and separates framework error
  from FNO error.

**Training boundary conditions (stress concentration).** Again the network is trained on boundary data for the
patch outline only, here the 128 displacements `g` (ux, uy at 64 nodes), drawn fresh at every step. Each sample is,
with equal probability, one of three kinds:

| Kind | Construction |
|---|---|
| Random smooth field | independent zero-mean periodic Gaussian random fields for ux and uy (same kernel and ℓ ∈ {0.1, 0.2, 0.3, 0.5, 1.0} as in the heat case), rescaled to a random peak amplitude |
| Homogeneous deformation | affine field `g = F (x − x_c)` with a random 2 × 2 matrix `F`, the shape a uniform pull, shear or bending produces on the patch outline |
| Sum of both | the two above added together |

| Property | Value |
|---|---|
| Amplitude | peak `|g|` of each term drawn log-uniformly from [0.01, 1] |
| Rigid-body motion | projected out of every sample (translations and rotation cost no energy) |
| Targets | exact: `u = (P g) @ basis`, from the 128 fine-mesh FEM unit solutions |
| Volume | batch of 32 new samples per step, 20,000 steps; validation on 256 fixed samples |

The affine fields are included because the main loading of interest, a far-field pull, produces exactly such a
linear displacement field on the patch outline, and random smooth fields alone would barely cover it.

**Test boundary conditions (stress concentration).** Plate-level loadings: displacements prescribed on the **left and
right edges** (17 nodes per edge, spacing 0.1); the top and bottom edges and the hole are traction-free. "Free" means
that component is not constrained. The load scale is δ = 0.2 (dimensionless; the problem is linear, so the scale is
arbitrary). None are used in training.

| Case | Left edge | Right edge | What it tests |
|---|---|---|---|
| bc1 | ux = 0, uy free (one mid-height node pinned in y) | ux = δ, uy free | uniaxial pull with free lateral contraction (the classical stress-concentration case) |
| bc2 | ux = 0, uy = 0 | ux = δ, uy = 0 | pull between fixed grips |
| bc3 | ux = 0, uy = 0 | ux = δ, uy = 0.5 δ | pull plus shear |
| bc4 | ux = 0, uy = 0 | ux = δ (1 + 0.5 cos(π (y − 0.8) / 0.8)), uy free | non-uniform pull, larger in the middle |
| bc5 | ux = 0, uy = 0 | ux = 2 δ (y − 0.8) / 0.8, uy free | bending-like loading (tension above, compression below) |

All five are scored in displacement and in the von Mises stress around the hole.

Results: *see `stress_concentration/single_hole_problem/results/comparison_table.md` and the figures next to it.*

## Running it

Both notebooks run on Colab (GPU recommended for retraining). Set `GITHUB_USER` in the first cell, then run top to bottom.

| Problem | Notebook |
|---|---|
| Heat conduction | [`heat_transfer/CEE292_Final_Project_FNOEM.ipynb`](heat_transfer/CEE292_Final_Project_FNOEM.ipynb) |
| Stress concentration | [`stress_concentration/CEE292_Stress_Concentration_FNOEM.ipynb`](stress_concentration/CEE292_Stress_Concentration_FNOEM.ipynb) |

Trained elements are committed (`heat_transfer/fno.pth`, `stress_concentration/fno.pth`), so the notebooks run with
`RETRAIN = False` by default. Set `RETRAIN = True` to regenerate the data and retrain.

From a terminal (after `pip install gmsh` and the packages in `requirements.txt`):

```bash
# heat conduction
cd heat_transfer
PYTHONPATH=.. python fno/generate_fno_data.py
PYTHONPATH=.. python fno/train_fno.py --steps 20000 --device cuda
PYTHONPATH=.. python single_hole_problem/compare_all.py

# stress concentration
cd ../stress_concentration
PYTHONPATH=.. python fno/generate_fno_data.py
PYTHONPATH=.. python fno/train_fno.py --steps 20000 --device cuda
PYTHONPATH=.. python single_hole_problem/compare_fem_fno.py
```

Scripts use relative paths, so run them from inside the problem folder, as above.

## Limitations

- One hole, one trained network per geometry (and per ν for elasticity), linear problems only.
- A handful of test boundary conditions per problem, and single training runs; GPU training is not bit-for-bit
  repeatable, so error values vary slightly between runs.
- Stresses in the patch are computed from grid finite differences, so the peak at the hole edge is sampled at
  cell centres and slightly underestimated, for every method alike.

## Credit and license

The NOEM method, the original code and the heat-transfer example are the work of the authors cited below; this
fork keeps their Apache-2.0 license (`LICENSE.txt`). Our additions are described above.

```
@article{ouyang2026neural,
  author  = {Ouyang, Weihang and Shin, Yeonjong and Liu, Si-Wei and Lu, Lu},
  title   = {Neural-operator element method: Efficient and scalable finite element method enabled by reusable neural operators},
  journal = {Nature Computational Science},
  volume  = {6},
  pages   = {417–429},
  year    = {2026},
  doi     = {https://doi.org/10.1038/s43588-026-00974-2}
}
```
