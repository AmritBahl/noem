# Stress concentration: plate with a hole under tension (FNO element)

Linear-elastic analogue of `heat_transfer/`: a 1.6 x 1.6 plate with a circular hole (r = 0.15) is pulled
at one end. The central 0.8 x 0.8 patch containing the hole is replaced by a **neural operator element**
(an FNO, not a DeepONet), while the rest of the plate uses ordinary 3-node triangles.

* Plane stress, E = 1, nu = 0.3. Loads are dimensionless displacements (the problem is linear, so the
  scale is arbitrary; delta = 0.2 is used so patch-boundary displacements fall in the FNO's training range).
* The element maps the 64 boundary-node displacements (128 dofs: ux, uy) of the patch to the displacement
  field on an 81 x 81 grid. Its strain energy `E(g)` gives nodal forces `q = dE/dg` and a 128 x 128 stiffness
  `K = d2E/dg2`, exactly as in the heat-transfer element.
* Reference: standard FEM of the whole plate with the hole meshed finely.

## Layout

```
stress_concentration/
  fem_solver/
    elasticity.py          CST plane-stress assembly, Dirichlet solve, stresses
    meshing.py             gmsh meshes (reference plate; NOEM plate with the patch removed) + boundary node lookup
    noem_solver.py         Newton solver that couples the triangles with a neural element
    element/fno_element.py FNO element: get_q, get_k, get_grid, get_field
    element/exact_element.py   ideal linear element from the exact condensed stiffness (validation baseline)
  fno/
    fno_geometry.py        perimeter/Coons lift, rigid-body projector, 2x2 Gauss gradients
    fno_model.py           FNO + geometry wrapper, strain energy, chunked Hessian
    generate_fno_data.py   128 fine-mesh FEM basis solves, K_exact  -> fno/fno_basis_data.npz
    train_fno.py           training -> fno.pth
  single_hole_problem/
    make_test_bcs.py       writes bc1..bc5.npz (committed)
    compare_fem_fno.py     FEM vs NOEM(exact element) vs NOEM(FNO), figures + table
```

## Run (from `stress_concentration/`, repo root on `PYTHONPATH`)

```bash
pip install gmsh
PYTHONPATH=.. python fno/generate_fno_data.py                 # ~1 min; writes fno/fno_basis_data.npz
PYTHONPATH=.. python fno/train_fno.py --steps 20000 --device cuda   # writes fno.pth
PYTHONPATH=.. python single_hole_problem/compare_fem_fno.py   # needs fno.pth
```

## Differences from the heat-transfer element (and why)

| | heat transfer | stress concentration |
|---|---|---|
| unknown | scalar T | vector (ux, uy) |
| BC dofs | 64 | 128 (interleaved) |
| null space of K | constants (1) | 2 translations + 1 rotation (3) |
| basis solves | 64 | 128 |
| energy quadrature | 1 point per cell | 2 x 2 Gauss (1 point has hourglass modes and a 6.0% stiffness floor vs 2.1% for Gauss) |

* **Rigid-body motion** is projected out of the boundary data inside the model (`P g`) and added back
  analytically for plotting. The element's forces and stiffness therefore annihilate rigid motion exactly.
* **Training boundary data** is a mix of periodic Gaussian random fields, random homogeneous deformations
  (affine fields, which is what a far-field pull looks like on the patch outline) and their sum, with
  log-uniform amplitude in [0.01, 1].
* **E is a pure scale** (the field depends only on nu), so the element multiplies its unit-modulus energy by E.
  nu is baked into the trained network and checked when the element is loaded.
* **`NOEM (exact element)`** uses the exact condensed stiffness as a linear element. It validates the NOEM
  assembly (it matches the full FEM to within 0.07-0.16% in displacement on the five test cases) and separates framework error from FNO error.
* The solver keeps the element tangent fixed between iterations (refreshing it if convergence slows), because
  one 128 x 128 Hessian costs 128 backward passes through the FNO.

## Limits

Single hole, one Poisson ratio per trained network, plane stress, small strain, linear elasticity.
Stresses inside the patch are computed from grid finite differences, so the peak at the hole edge is
sampled at cell centres and is slightly below the true edge value (for every method alike).
