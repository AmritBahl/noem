"""
Neural-operator-element solver for linear elasticity.

The plate is meshed with CST triangles everywhere except the central patch, whose interior (and
hole) is replaced by one "neural element". The element provides, as functions of the 128
displacement dofs on the patch outline (interleaved ux, uy):
    get_q(g) -> internal nodal forces dE/dg            (128,)
    get_k(g) -> tangent stiffness   d2E/dg2            (128, 128)
Newton iteration on the global residual  r = f_ext - f_int(u),  f_int = K_tri u + q_element(u_patch).
Loading is by prescribed displacements (f_ext = 0).

Because the learned element is only approximately linear, the tangent K is evaluated once and
reused ("modified Newton"); it is refreshed whenever the residual stops shrinking quickly.
The element runs in single precision, so the relative residual cannot go much below ~1e-6;
the default tolerance is 1e-5, and the iteration also stops if the residual stalls right after a
tangent refresh (reported as converged=False, stalled=True).
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from stress_concentration.fem_solver.elasticity import assemble_K


def solve(nodes, tri, E, nu, fixed_dofs, fixed_vals, patch_nodes, element,
          tol=1e-5, max_iter=25, verbose=True):
    n = len(nodes)
    ndof = 2 * n
    K_tri = assemble_K(nodes, tri, E, nu)

    pd = np.stack([2 * patch_nodes, 2 * patch_nodes + 1], 1).ravel()      # interleaved, matches element
    rows, cols = np.repeat(pd, len(pd)), np.tile(pd, len(pd))

    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    free = np.setdiff1d(np.arange(ndof), fixed_dofs)
    u = np.zeros(ndof)
    u[fixed_dofs] = fixed_vals

    t0 = time.perf_counter()
    K_el, K_glob_ff, prev, history = None, None, None, []
    converged, stalled, refreshed = False, False, False
    for it in range(max_iter + 1):
        f_int = K_tri @ u
        f_int[pd] += element.get_q(u[pd])
        r = -f_int
        r[fixed_dofs] = 0.0
        scale = max(np.linalg.norm(f_int), 1e-300)
        res = np.linalg.norm(r[free]) / scale
        history.append(res)
        if verbose:
            print(f"  NOEM iteration {it}: relative residual {res:.3e}")
        if res < tol:
            converged = True
            break
        if it == max_iter:
            break
        if refreshed and prev is not None and res > 0.9 * prev:
            stalled = True
            break
        refreshed = False
        if K_el is None or (prev is not None and res > 0.5 * prev):
            refreshed = True
            K_el = element.get_k(u[pd])
            K_glob = K_tri + sp.csr_matrix((K_el.ravel(), (rows, cols)), shape=(ndof, ndof))
            K_glob_ff = spla.splu(K_glob[free][:, free].tocsc())
        u[free] += K_glob_ff.solve(r[free])
        prev = res
    info = dict(iterations=len(history) - 1, residuals=history, converged=converged, stalled=stalled,
                time=time.perf_counter() - t0)
    return u.reshape(-1, 2), info
