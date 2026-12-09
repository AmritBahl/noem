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

Five loading cases (`bc1`–`bc5`: uniaxial pull, fixed grips, pull plus shear, non-uniform pull, bending-like load) are
scored in displacement and in the von Mises stress around the hole.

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
