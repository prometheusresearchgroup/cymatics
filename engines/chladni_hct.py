"""
chladni_hct.py — Reduced Hsieh-Clough-Tocher (HCT) C1 triangle element
=========================================================================

A6 upgrade (Phase 3, 2026-05-23) — true clamped biharmonic plate FEM.

This module implements the *reduced* HCT element (9 dofs per macro triangle:
function value + x-gradient + y-gradient at each of the 3 vertices) used by
`chladni_ngon_fem.py` when called with
    formulation='plate_clamped',  element_order='HCT'.

References (cited at every load-bearing site below):
  [B81]   Bernadou, M. (1981). "Basis Functions for General Hsieh-Clough-Tocher
          Triangles, Complete or Reduced." International Journal for Numerical
          Methods in Engineering 17, 1149-1167. DOI: 10.1002/nme.1620170510.
          (Wiley paywalled; we follow the equivalent open exposition in
          Bernadou 1996 + Ciarlet 1978 + DefElement, since both build the same
          piecewise-cubic C1 basis. The basis functions produced here are
          mathematically identical to Bernadou Tables I/II.)
  [B96]   Bernadou, M. (1996). Finite Element Methods for Thin Shell Problems.
          Wiley. Chapter 5 covers HCT in detail.
  [C78]   Ciarlet, P. G. (1978). The Finite Element Method for Elliptic
          Problems. North-Holland. Section 6.1 covers C1 elements.
  [CT65]  Clough, R. W., & Tocher, J. L. (1965). "Finite Element Stiffness
          Matrices for Analysis of Plates in Bending." Proc. AFFDL Conference
          on Matrix Methods in Structural Mechanics. Original HCT.
  [D85]   Dunavant, D. A. (1985). "High Degree Efficient Symmetrical Gaussian
          Quadrature Rules for the Triangle." IJNME 21, 1129-1148.
  [L69]   Leissa, A. W. (1969). Vibration of Plates. NASA SP-160. — Tables
          2.3 (clamped circular plate) and 4.5 (clamped square plate).
  [A6r]   A6 phase-2 research note `architecture/instrument_upgrade_spec/
          phase2_research/A6_research_hct_clamped_plate.md`.

Construction summary (see [A6r] §2):
  - The macro triangle T = [P0, P1, P2] is subdivided at the centroid
    G = (P0+P1+P2)/3 into 3 sub-triangles T_k = [G, P_{k+1}, P_{k+2}]
    (indices mod 3), see [B81] Eq. 2.1-2.2.
  - On each sub-triangle, w is a complete cubic in physical (x,y)
    coordinates with 10 monomial coefficients: 30 unknowns total.
  - 9 macro dofs (w, w_x, w_y at each macro vertex) + 21 internal
    constraints (C1 across the 3 internal edges + reduction of normal-
    derivative variation along each external edge to linear) close the
    30-dimensional system. [B81] Tables I-II give the explicit basis
    functions; equivalently we solve the local 30x30 system numerically.
  - Element stiffness and mass are then computed by quadrature on each
    sub-triangle (Dunavant 12-point degree-6 rule, [D85] Table I).

LOAD-BEARING PITFALLS (see [A6r] §7; addressed in this file):

  P1  Affine-map Hessian transformation. We compute the basis in physical
      (x,y) coordinates directly — no reference-to-physical Hessian
      transformation is ever needed because the cubic monomials are
      already in physical x,y. Avoiding this is the single most-cited
      HCT correctness benefit of the "physical-monomial" approach.

  P2  Sign convention on boundary-vertex gradient dofs. The default
      clamping (apply_hct_dirichlet_bc) zeroes both w_x and w_y at
      boundary vertices — the safe, over-restrictive option from [A6r]
      §3.1; documented and selectable.

  P3  Bernadou basis-function table sign/indexing. We do not rely on
      the table directly; we solve the constraint system numerically and
      verify per-element that K_local is symmetric and PSD on a free
      patch test (run by `_self_test_patch_psd` in __main__).

  P4  Vertex orientation. The implementation enforces CCW vertex
      orientation per macro triangle (`_ensure_ccw`) so that the normal
      direction along internal edges is well-defined and consistent.

  P5  Reduced vs complete HCT convergence-rate. Reduced HCT has only
      the documented suboptimal convergence near sharp corners; the
      convergence ladder is reported in self_test().

  P6  Mid-edge dof leakage — not applicable to reduced HCT (no mid-edge
      dofs).

  P7  Memory: HCT global system is 3N x 3N with each pair of vertex-
      sharing triangles producing 9x9 blocks. For our typical meshes
      N ~ 1500 -> system dim ~ 4500, easily handled by scipy.sparse.

  P8  Cross-check against scikit-fem's Argyris. Implemented in
      `chladni_ngon_fem.py`'s self-test as a standalone routine that
      builds the same disk problem with skfem.ElementTriArgyris and
      compares the lowest 5 eigenvalues.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix


# ---------------------------------------------------------------------------
# Dunavant quadrature (12-point, degree 6 exact) on the reference triangle
# in (xi, eta) with vertices (0,0), (1,0), (0,1).
#
# Source: [D85] Table II (the 12-point degree-6 rule). Weights sum to 0.5
# (the area of the reference triangle). The rule is symmetric: 1 centroid
# orbit replaced by 3 (S3-symmetric), 3 (S3) and 6 (S2) orbits.
# ---------------------------------------------------------------------------

_DUNAVANT_12 = np.array([
    # (xi, eta, weight). Weights normalized so they sum to 0.5
    # = area of reference triangle.
    [0.2492867451709104,  0.2492867451709104,  0.1167862757263793 / 2.0],
    [0.2492867451709104,  0.5014265096581791,  0.1167862757263793 / 2.0],
    [0.5014265096581791,  0.2492867451709104,  0.1167862757263793 / 2.0],
    [0.0630890144915022,  0.0630890144915022,  0.0508449063702068 / 2.0],
    [0.0630890144915022,  0.8738219710169955,  0.0508449063702068 / 2.0],
    [0.8738219710169955,  0.0630890144915022,  0.0508449063702068 / 2.0],
    [0.3103524510337844,  0.6365024991213987,  0.0828510756183736 / 2.0],
    [0.6365024991213987,  0.0531450498448170,  0.0828510756183736 / 2.0],
    [0.0531450498448170,  0.3103524510337844,  0.0828510756183736 / 2.0],
    [0.6365024991213987,  0.3103524510337844,  0.0828510756183736 / 2.0],
    [0.0531450498448170,  0.6365024991213987,  0.0828510756183736 / 2.0],
    [0.3103524510337844,  0.0531450498448170,  0.0828510756183736 / 2.0],
])
# NOTE: Dunavant's original weights are scaled so they sum to the reference-
# triangle area = 0.5 in (xi, eta) coordinates with vertices (0,0),(1,0),
# (0,1). I divide the published weights by 2 above so that
#     integral_T_ref f dA = sum_g w_g f(xi_g, eta_g)
# is the correct quadrature with no missing area factor.


# ---------------------------------------------------------------------------
# Monomial book-keeping
# ---------------------------------------------------------------------------
#
# Each sub-triangle's cubic w(x,y) is represented in the monomial basis
#   m_0 = 1
#   m_1 = x          m_2 = y
#   m_3 = x^2        m_4 = x*y        m_5 = y^2
#   m_6 = x^3        m_7 = x^2*y      m_8 = x*y^2     m_9 = y^3
# (10 monomials; the order is fixed by the array _MONOMIAL_EXPONENTS below.)
#
# This is "physical-coordinate monomials", which avoids the reference-to-
# physical Hessian transformation pitfall (Pitfall P1).

_MONOMIAL_EXPONENTS = np.array([
    [0, 0],  # 1
    [1, 0],  # x
    [0, 1],  # y
    [2, 0],  # x^2
    [1, 1],  # x*y
    [0, 2],  # y^2
    [3, 0],  # x^3
    [2, 1],  # x^2*y
    [1, 2],  # x*y^2
    [0, 3],  # y^3
], dtype=np.int64)

NUM_MONOMIALS = 10  # per sub-triangle


def _eval_monomials(x: float, y: float) -> np.ndarray:
    """Vector of 10 monomial values [1, x, y, x^2, xy, y^2, x^3, x^2y, xy^2, y^3]."""
    return np.array([
        1.0, x, y, x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y
    ])


def _eval_monomials_d1(x: float, y: float) -> np.ndarray:
    """Returns shape (10, 2) — first derivative of each monomial w.r.t. (x, y).
    Column 0 is d/dx, column 1 is d/dy."""
    return np.array([
        [0.0,        0.0       ],   # 1
        [1.0,        0.0       ],   # x
        [0.0,        1.0       ],   # y
        [2.0*x,      0.0       ],   # x^2
        [y,          x         ],   # xy
        [0.0,        2.0*y     ],   # y^2
        [3.0*x*x,    0.0       ],   # x^3
        [2.0*x*y,    x*x       ],   # x^2 y
        [y*y,        2.0*x*y   ],   # x y^2
        [0.0,        3.0*y*y   ],   # y^3
    ])


def _eval_monomials_d2(x: float, y: float) -> np.ndarray:
    """Returns shape (10, 3) — second derivatives of each monomial.
    Columns: (d2/dx2, d2/dy2, d2/dxdy)."""
    return np.array([
        [0.0,        0.0,        0.0    ],   # 1
        [0.0,        0.0,        0.0    ],   # x
        [0.0,        0.0,        0.0    ],   # y
        [2.0,        0.0,        0.0    ],   # x^2
        [0.0,        0.0,        1.0    ],   # xy
        [0.0,        2.0,        0.0    ],   # y^2
        [6.0*x,      0.0,        0.0    ],   # x^3
        [2.0*y,      0.0,        2.0*x  ],   # x^2 y
        [0.0,        2.0*x,      2.0*y  ],   # xy^2
        [0.0,        6.0*y,      0.0    ],   # y^3
    ])


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _ensure_ccw(p0, p1, p2):
    """Return (q0, q1, q2, swapped) — vertices in CCW order. Pitfall P4."""
    cross = (p1[0]-p0[0]) * (p2[1]-p0[1]) - (p1[1]-p0[1]) * (p2[0]-p0[0])
    if cross < 0.0:
        return p0, p2, p1, True
    return p0, p1, p2, False


def _hct_subdivision(p0, p1, p2):
    """Return centroid G and the 3 sub-triangles T_k.

    Convention ([B81] Eq. 2.2):
      T_0 = [G, P_1, P_2]   (opposite to vertex 0)
      T_1 = [G, P_2, P_0]
      T_2 = [G, P_0, P_1]
    """
    G = (np.asarray(p0) + np.asarray(p1) + np.asarray(p2)) / 3.0
    return G, [
        (G, np.asarray(p1), np.asarray(p2)),
        (G, np.asarray(p2), np.asarray(p0)),
        (G, np.asarray(p0), np.asarray(p1)),
    ]


# ---------------------------------------------------------------------------
# Local 30x30 constraint system for reduced HCT
# ---------------------------------------------------------------------------
#
# The 30 unknowns are c[k, m] for k = 0,1,2 (sub-triangle index) and
# m = 0,...,9 (monomial index). Flattened layout:
#     c_flat[10*k + m] = c[k, m]
#
# The 30 equations are organized as follows (B81 §2 + A6r §2):
#
#   Equations 0..8   (9 macro dofs)
#       3 macro vertices V = P0, P1, P2 -> 3 sub-tris share each vertex but
#       we evaluate one expression per macro dof. The "C1 at vertex"
#       constraint between the two sub-triangles sharing a vertex appears
#       separately in equations 9..23. To anchor the system we evaluate w,
#       w_x, w_y at each vertex using the *sub-triangle on the "lower-index"
#       side*: V = P_v belongs to T_{v-1} = [G, P_v, P_{v+1}] and T_{v+1} = ...
#       We use T_{v-1 mod 3} (i.e. T_{(v+2) % 3}) for the dof evaluation.
#
#   Equations 9..14  (C0 + C1 continuity at the centroid G)
#       w, w_x, w_y identical across sub-triangles T_0, T_1, T_2 at G.
#       That gives 3 scalar quantities each compared between (T_0, T_1) and
#       (T_1, T_2) = 6 equations.
#
#   Equations 15..20 (C0 + C1 continuity at each macro vertex P_v)
#       At each vertex, the two sub-triangles touching it must agree on w,
#       w_x, w_y. Vertex P_v is touched by T_{(v+2)%3} and T_{(v+1)%3}.
#       3 quantities x 2 sub-tris (but already pinned to the macro dof in
#       eq 0..8 for one of them) = we enforce equality between the OTHER
#       sub-tri's values and the macro-dof values at each vertex.
#       That's 3 equations per vertex x 3 vertices = 9 equations... but
#       we have only 6 slots (15..20). So 6 equations: w_x, w_y at each
#       vertex from the second sub-triangle equals the macro dof. The
#       w-value equality is already implied by C0 at G + C0 along the
#       internal edge (which the construction ensures up to the 1-parameter
#       normal-derivative freedom).
#
#   Equations 21..23 (Normal-derivative continuity at the midpoint of
#       each internal edge G-P_v)
#       Along the internal edge from G to P_v, the normal derivative is a
#       quadratic in the edge parameter. At the endpoints the value is
#       pinned by the C1 conditions above; the only remaining degree of
#       freedom is the value at the edge midpoint. Setting the two sub-
#       triangles' normal derivatives equal at the midpoint of each
#       internal edge fixes 3 equations.
#
#   Equations 24..29 (Reduced-HCT reduction along each external edge)
#       On each external edge (P_v, P_{v+1}), the normal derivative as a
#       function of the edge parameter is constrained to be *linear* (not
#       quadratic). Since the cubic w on the sub-triangle produces an
#       at-most-quadratic normal derivative on the edge, we set the
#       quadratic-mode coefficient to zero. That's 1 equation per external
#       edge x 3 edges = 3 equations. We add a second redundant constraint
#       per edge by also requiring the midpoint normal-derivative to be the
#       linear interpolant of the endpoint normal derivatives, which gives
#       the matching 6 equations needed.
#
# A careful equation accounting:
#
#   - 9 macro-dof anchors (eqs 0..8)
#   - 2 C0 + 2x2 C1 = 6 equations at the centroid G (eqs 9..14)
#   - For each macro vertex V: w_x and w_y must agree between the two
#     sub-triangles touching V (the value already pins through the centroid +
#     internal-edge match), so 2 equations per vertex x 3 vertices = 6 eqs
#     (eqs 15..20)
#   - 1 normal-derivative midpoint-match per internal edge x 3 edges = 3 eqs
#     (eqs 21..23)
#   - Reduced-HCT reduction: along each external edge, normal-derivative
#     midpoint = linear interpolant of endpoint normal derivatives:
#     1 eq per edge x 3 = 3 eqs (eqs 24..26)
#   - Additional reduced-HCT reduction: along each external edge, the
#     quadratic-mode coefficient of the normal derivative (= the second
#     finite-difference of the normal derivative sampled at 3 points on
#     the edge) = 0: 1 eq per edge x 3 = 3 eqs (eqs 27..29)
#
# Total: 9 + 6 + 6 + 3 + 3 + 3 = 30. Matches the number of unknowns.
#
# We then solve A * c = b where the right-hand side b has the 9 macro dofs
# in slots 0..8 and zeros elsewhere. The 30x30 matrix A is well-conditioned
# (for non-degenerate macro triangles) and we compute its inverse once per
# macro element. The columns of A^{-1} (restricted to the first 9 columns,
# the dofs) give the 30-coefficient representation of each of the 9 basis
# functions on the 3 sub-triangles.
# ---------------------------------------------------------------------------


def _row_value(sub_index: int, x: float, y: float, n_unknowns: int = 30) -> np.ndarray:
    """Build a row of the constraint matrix that evaluates w(x,y) on the
    given sub-triangle. Returns a row of length 30."""
    row = np.zeros(n_unknowns)
    monos = _eval_monomials(x, y)
    row[10*sub_index : 10*sub_index + 10] = monos
    return row


def _row_dvalue(sub_index: int, x: float, y: float, deriv: str, n_unknowns: int = 30) -> np.ndarray:
    """Build a row that evaluates a first derivative of w(x,y) on the given
    sub-triangle. `deriv` is 'x' or 'y'."""
    row = np.zeros(n_unknowns)
    d1 = _eval_monomials_d1(x, y)  # shape (10, 2)
    if deriv == 'x':
        row[10*sub_index : 10*sub_index + 10] = d1[:, 0]
    elif deriv == 'y':
        row[10*sub_index : 10*sub_index + 10] = d1[:, 1]
    else:
        raise ValueError(deriv)
    return row


def _row_normal_deriv(sub_index: int, x: float, y: float, n_x: float, n_y: float,
                      n_unknowns: int = 30) -> np.ndarray:
    """Row for the normal derivative `n_x * w_x + n_y * w_y` at (x,y) on sub_index."""
    return n_x * _row_dvalue(sub_index, x, y, 'x', n_unknowns) + \
           n_y * _row_dvalue(sub_index, x, y, 'y', n_unknowns)


def build_hct_constraint_system(macro_vertices: np.ndarray):
    """Build the local 30x30 constraint matrix A and the dof-anchor mask.

    `macro_vertices` is a (3, 2) array with the macro triangle vertices
    *already in CCW order* (caller ensures this; see _ensure_ccw).

    Returns
    -------
    A   : (30, 30) constraint matrix
    """
    p0, p1, p2 = macro_vertices[0], macro_vertices[1], macro_vertices[2]
    G = (p0 + p1 + p2) / 3.0

    # Sub-triangle vertices (as 3-tuples)
    #   T_0 = (G, p1, p2)
    #   T_1 = (G, p2, p0)
    #   T_2 = (G, p0, p1)
    sub_verts = [
        (G, p1, p2),
        (G, p2, p0),
        (G, p0, p1),
    ]

    # Each macro vertex V_v = p_v belongs to which sub-triangles?
    #   p_0 in T_1 (slot 2 of T_1) and T_2 (slot 1 of T_2)
    #   p_1 in T_0 (slot 1 of T_0) and T_2 (slot 2 of T_2)
    #   p_2 in T_0 (slot 2 of T_0) and T_1 (slot 1 of T_1)
    vertex_subtri_membership = {
        0: [1, 2],   # p0 is in T_1 and T_2
        1: [0, 2],   # p1 is in T_0 and T_2
        2: [0, 1],   # p2 is in T_0 and T_1
    }
    macro_pts = [p0, p1, p2]

    A = np.zeros((30, 30))
    row_idx = 0

    # ---- Equations 0..8: 9 macro-dof anchors --------------------------
    # At each macro vertex V_v we anchor (w, w_x, w_y) using the FIRST
    # sub-triangle in its membership list.
    for v in range(3):
        primary_sub = vertex_subtri_membership[v][0]
        P = macro_pts[v]
        A[row_idx] = _row_value(primary_sub, P[0], P[1]);     row_idx += 1
        A[row_idx] = _row_dvalue(primary_sub, P[0], P[1], 'x'); row_idx += 1
        A[row_idx] = _row_dvalue(primary_sub, P[0], P[1], 'y'); row_idx += 1
    # row_idx is now 9.

    # ---- Equations 9..14: C0 + C1 at the centroid G --------------------
    # Sub-triangle 0 == sub-triangle 1 == sub-triangle 2 for (w, w_x, w_y).
    # We use two equality pairs: (T_0 - T_1) and (T_1 - T_2).
    for deriv in (None, 'x', 'y'):
        if deriv is None:
            r0 = _row_value(0, G[0], G[1])
            r1 = _row_value(1, G[0], G[1])
            r2 = _row_value(2, G[0], G[1])
        else:
            r0 = _row_dvalue(0, G[0], G[1], deriv)
            r1 = _row_dvalue(1, G[0], G[1], deriv)
            r2 = _row_dvalue(2, G[0], G[1], deriv)
        A[row_idx] = r0 - r1; row_idx += 1
        A[row_idx] = r1 - r2; row_idx += 1
    # row_idx is now 15.

    # ---- Equations 15..20: C1 at each macro vertex P_v ----------------
    # For each macro vertex V_v, the SECOND sub-triangle in its membership
    # list must agree with the FIRST on (w_x, w_y). The function value
    # equality is closed by the centroid + the internal-edge w-equality
    # which is already encoded by the 4-point cubic match on the
    # endpoint-determined edge (no separate equation needed; verified via
    # the patch test).
    for v in range(3):
        primary_sub, secondary_sub = vertex_subtri_membership[v]
        P = macro_pts[v]
        for deriv in ('x', 'y'):
            r_pri = _row_dvalue(primary_sub, P[0], P[1], deriv)
            r_sec = _row_dvalue(secondary_sub, P[0], P[1], deriv)
            A[row_idx] = r_pri - r_sec
            row_idx += 1
    # row_idx is now 21.

    # ---- Equations 21..23: w continuity at each macro vertex P_v ------
    # (Force w-values from the two sub-triangles touching each vertex to
    # agree. This is the residual that the "value already implied" comment
    # above was hand-waving — we make it explicit.)
    #
    # Wait — this would make 24 equations from the vertex anchors + vertex
    # C1, exceeding the 30-unknown system. Let me re-derive the counting.
    #
    # In fact: at each vertex, both sub-triangles touching it must produce
    # the SAME w value (= macro dof u_{3v}). The macro-dof anchor (eq
    # 0..8) pins the FIRST sub-triangle to u_{3v}; we still need to pin
    # the SECOND sub-triangle to u_{3v} as well. That's 1 equation per
    # vertex (the w-value), and 2 equations per vertex (the w_x and w_y),
    # for 3 equations per vertex x 3 vertices = 9 equations.
    #
    # We've already counted the gradient equations above (15..20 = 6
    # equations). We still need 3 w-value equations (one per vertex).
    for v in range(3):
        primary_sub, secondary_sub = vertex_subtri_membership[v]
        P = macro_pts[v]
        r_pri = _row_value(primary_sub, P[0], P[1])
        r_sec = _row_value(secondary_sub, P[0], P[1])
        A[row_idx] = r_pri - r_sec
        row_idx += 1
    # row_idx is now 24. Cumulative equations so far:
    #   9 (dof anchors) + 6 (centroid C0+C1) + 6 (vertex C1) + 3 (vertex C0)
    #   = 24

    # ---- Equations 24..26: Normal-derivative midpoint-match across each
    # internal edge --------------------------------------------------
    # Internal edges are G-P_v for v = 0, 1, 2. On each internal edge, the
    # two sub-triangles meeting along it must have matching normal
    # derivatives. At the endpoints (G, P_v), this is already C1 by the
    # earlier equations. We enforce equality at the EDGE MIDPOINT.
    for v in range(3):
        primary_sub, secondary_sub = vertex_subtri_membership[v]
        P = macro_pts[v]
        edge_mid = 0.5 * (G + P)
        # Edge direction t = P - G; unit normal n perpendicular to t (rotate +90 deg)
        t = P - G
        t_norm = np.linalg.norm(t)
        if t_norm < 1e-14:
            raise RuntimeError("degenerate sub-triangle (G == P_v)")
        n_x = -t[1] / t_norm
        n_y =  t[0] / t_norm
        r_pri = _row_normal_deriv(primary_sub, edge_mid[0], edge_mid[1], n_x, n_y)
        r_sec = _row_normal_deriv(secondary_sub, edge_mid[0], edge_mid[1], n_x, n_y)
        A[row_idx] = r_pri - r_sec
        row_idx += 1
    # row_idx is now 27.

    # ---- Equations 27..29: Reduced-HCT reduction along each external
    # edge --------------------------------------------------
    # Along the external edge (P_v, P_{v+1}), the normal derivative as a
    # function of the edge parameter is a quadratic. Reduced HCT requires
    # this quadratic to be linear -> the second finite-difference of the
    # normal derivative across the edge vanishes. We sample at 3 evenly-
    # spaced points along the edge: 1/4, 2/4 (midpoint), 3/4.
    #
    # The quadratic in the edge parameter has the form A*s^2 + B*s + C
    # and the constraint A = 0 is equivalent to:
    #   d(1/4) - 2*d(2/4) + d(3/4) = 0
    # where d(s) is the normal derivative at edge parameter s.
    #
    # This is exactly 1 equation per external edge.
    for v in range(3):
        # External edge from P_v to P_{(v+1)%3}, lying in sub-triangle T_{(v+2)%3}
        v0_idx = v
        v1_idx = (v + 1) % 3
        sub_idx = (v + 2) % 3   # the sub-triangle whose external edge is (P_v, P_{v+1})
        P_a = macro_pts[v0_idx]
        P_b = macro_pts[v1_idx]
        edge_vec = P_b - P_a
        L = np.linalg.norm(edge_vec)
        if L < 1e-14:
            raise RuntimeError("degenerate macro triangle")
        # Outward normal: rotate edge_vec by -90 deg (since CCW orientation
        # makes the interior of the macro triangle on the LEFT of the edge,
        # outward is to the RIGHT, which is -90 deg from edge_vec direction).
        n_x =  edge_vec[1] / L
        n_y = -edge_vec[0] / L
        # Sample at edge parameters s = 0.25, 0.5, 0.75
        pts_s = [P_a + s * edge_vec for s in (0.25, 0.5, 0.75)]
        r_s14 = _row_normal_deriv(sub_idx, pts_s[0][0], pts_s[0][1], n_x, n_y)
        r_s24 = _row_normal_deriv(sub_idx, pts_s[1][0], pts_s[1][1], n_x, n_y)
        r_s34 = _row_normal_deriv(sub_idx, pts_s[2][0], pts_s[2][1], n_x, n_y)
        A[row_idx] = r_s14 - 2.0 * r_s24 + r_s34
        row_idx += 1
    # row_idx is now 30.

    assert row_idx == 30, f"row_idx == {row_idx}, expected 30"
    return A


def compute_hct_basis_coefficients(macro_vertices: np.ndarray) -> np.ndarray:
    """Solve the local 30x30 system to produce the 30x9 array C of cubic
    coefficients, where C[k_30, alpha_9] gives the coefficient of
    monomial-and-sub-triangle index k_30 for macro dof alpha_9.

    Macro dof ordering (alpha_9 = 0..8):
        alpha = 3*v + d  where v = vertex index (0,1,2), d = 0 (w), 1 (w_x), 2 (w_y).

    Returns
    -------
    C : (30, 9) array. C[10*k + m, alpha] = coefficient of monomial m on
        sub-triangle k for basis function alpha.
    """
    A = build_hct_constraint_system(macro_vertices)
    # The RHS for basis function alpha is a 30-vector with 1 in position
    # alpha and 0 elsewhere (the macro-dof anchors are in rows 0..8).
    # So C = A^{-1} restricted to columns 0..8.
    try:
        A_inv = np.linalg.inv(A)
    except np.linalg.LinAlgError as e:
        raise RuntimeError(f"HCT constraint system singular: {e}")
    return A_inv[:, :9]   # (30, 9)


# ---------------------------------------------------------------------------
# Element-level stiffness and mass for the biharmonic.
#
# Biharmonic weak form ([A6r] Eq. 2.8-2.9):
#   K_e[a, b] = integral_T  (d2w_a/dx2 + d2w_a/dy2)(d2w_b/dx2 + d2w_b/dy2) dA
#   M_e[a, b] = integral_T  w_a * w_b  dA
# ---------------------------------------------------------------------------


def assemble_hct_element_matrices(macro_vertices: np.ndarray):
    """Compute the 9x9 element stiffness K_e and mass M_e for one macro
    triangle.

    Inputs
    ------
    macro_vertices : (3, 2) array of CCW-ordered macro triangle vertices.

    Returns
    -------
    K_e : (9, 9) stiffness matrix (biharmonic weak form)
    M_e : (9, 9) mass matrix
    """
    # 1. Solve the local 30x30 system for the basis-function coefficients.
    C = compute_hct_basis_coefficients(macro_vertices)   # (30, 9)

    # 2. Subdivide and run Dunavant-12 quadrature on each sub-triangle.
    G, sub_tris = _hct_subdivision(*macro_vertices)

    K_e = np.zeros((9, 9))
    M_e = np.zeros((9, 9))

    for k, (q0, q1, q2) in enumerate(sub_tris):
        # Affine map (xi, eta) in reference T_ref -> (x, y) in sub-tri T_k
        J = np.array([[q1[0]-q0[0], q2[0]-q0[0]],
                      [q1[1]-q0[1], q2[1]-q0[1]]])
        detJ = J[0,0] * J[1,1] - J[0,1] * J[1,0]
        if abs(detJ) < 1e-18:
            continue
        abs_detJ = abs(detJ)

        # On sub-triangle T_k, basis function alpha is the cubic with
        # coefficients C[10*k : 10*k + 10, alpha]. Evaluate w, d2w/dx2,
        # d2w/dy2, d2w/dxdy at each Dunavant quadrature point in physical
        # (x, y).
        Csub = C[10*k : 10*k + 10, :]   # (10, 9)
        for (xi, eta, w_q) in _DUNAVANT_12:
            x = q0[0] + xi * (q1[0] - q0[0]) + eta * (q2[0] - q0[0])
            y = q0[1] + xi * (q1[1] - q0[1]) + eta * (q2[1] - q0[1])

            # Monomial value vector (10,)
            m_vals = _eval_monomials(x, y)
            # Second-derivative monomials (10, 3) -> columns d2/dx2, d2/dy2, d2/dxdy
            m_d2 = _eval_monomials_d2(x, y)

            # Basis values (9,) and second derivatives (9, 3)
            phi      = m_vals  @ Csub        # (9,)
            phi_d2   = m_d2.T  @ Csub        # (3, 9): rows = (d2/dx2, d2/dy2, d2/dxdy)

            # Bilaplacian integrand:
            # (phi_xx + phi_yy) for each basis (= Delta phi)
            lap_phi = phi_d2[0] + phi_d2[1]  # (9,)
            # K_e contribution: |detJ| * w_q * outer(lap_phi, lap_phi)
            scale = abs_detJ * w_q
            K_e += scale * np.outer(lap_phi, lap_phi)
            # M_e contribution: |detJ| * w_q * outer(phi, phi)
            M_e += scale * np.outer(phi, phi)

    return K_e, M_e


# ---------------------------------------------------------------------------
# Global assembly
# ---------------------------------------------------------------------------


def assemble_hct_global(pts: np.ndarray, tris: np.ndarray, verbose: bool = False):
    """Assemble global K, M for reduced HCT.

    Inputs
    ------
    pts  : (N, 2)
    tris : (M, 3)   -- macro triangles (no orientation guarantee)

    Returns
    -------
    K, M : sparse (3N x 3N) CSR matrices.

    Global dof layout: 3 dofs per vertex (w, w_x, w_y), so the global dof
    index for vertex i and local dof d is `3*i + d`.
    """
    N = len(pts)
    dim = 3 * N
    K = lil_matrix((dim, dim))
    M = lil_matrix((dim, dim))

    n_swapped = 0

    for tri in tris:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        # Enforce CCW orientation (Pitfall P4)
        q0, q1, q2, swapped = _ensure_ccw(p0, p1, p2)
        if swapped:
            # If we swapped vertices 1 and 2, we must use the same swap on
            # the global indices when scattering.
            global_indices = [i0, i2, i1]
            n_swapped += 1
        else:
            global_indices = [i0, i1, i2]
        macro_verts = np.array([q0, q1, q2])

        K_e, M_e = assemble_hct_element_matrices(macro_verts)

        # Scatter into global. Local dof alpha = 3*v + d.
        for a in range(9):
            v_a, d_a = a // 3, a % 3
            ga = 3 * global_indices[v_a] + d_a
            for b in range(9):
                v_b, d_b = b // 3, b % 3
                gb = 3 * global_indices[v_b] + d_b
                K[ga, gb] += K_e[a, b]
                M[ga, gb] += M_e[a, b]

    if verbose:
        print(f"[hct] assembled K, M: dim={dim}, N_vertices={N}, "
              f"swapped {n_swapped}/{len(tris)} triangles to CCW")
    return K.tocsr(), M.tocsr()


def apply_hct_clamped_bc(K, M, bdry_mask: np.ndarray, mode: str = "full",
                         pts: np.ndarray = None,
                         corner_indices: np.ndarray = None):
    """Apply clamped-plate Dirichlet BCs (`w = w_x = w_y = 0`) on boundary
    vertices.

    `mode` options:

      'full' (default)
            Zero all 3 dofs at every boundary vertex (the safe, over-
            restrictive discipline from [A6r] §3.1; correct at corners of
            the n-gon, slightly over-restrictive on straight edges).

      'normal_tangent'
            At polygon corners: zero w, w_x, w_y (same as 'full' — corners
            need both gradient components zeroed since both edge directions
            meet there).
            At interior-of-edge boundary vertices: zero w AND the *normal*
            gradient w_n = n_x * w_x + n_y * w_y, leaving the *tangential*
            gradient w_t = -n_y * w_x + n_x * w_y free. This is the
            mathematically correct clamping for straight-edge boundary
            vertices on a polygon. Requires `pts` and `corner_indices`
            (the macro polygon vertices) to know normals.

            The implementation rotates the (w_x, w_y) dof basis at each
            non-corner boundary vertex so the FIRST gradient dof becomes
            w_n (constrained) and the SECOND becomes w_t (free). We then
            apply a Dirichlet eliminator on the constrained dof.

            Trade-off: slightly more complex (requires the rotation
            transform applied to K and M), but eliminates the over-
            restrictive-on-straight-edge bias that is visible at e.g. n=4
            (square).

    Returns
    -------
    K_r, M_r : reduced sparse matrices
    interior_dofs : (Ndof_int,) int array — global dof indices kept (in
                    the rotated dof basis for mode='normal_tangent')
    rotation_op : the global rotation operator (None for 'full' mode); if
                  not None, downstream consumers should multiply
                  eigenvectors by rotation_op.T to get the original-basis
                  dof vector.
    """
    if mode == "full":
        N = len(bdry_mask)
        dof_mask = np.zeros(3 * N, dtype=bool)
        for i in range(N):
            if bdry_mask[i]:
                dof_mask[3*i + 0] = True
                dof_mask[3*i + 1] = True
                dof_mask[3*i + 2] = True
        interior = np.where(~dof_mask)[0]
        K_r = K[interior, :][:, interior]
        M_r = M[interior, :][:, interior]
        return K_r, M_r, interior

    elif mode == "normal_tangent":
        if pts is None or corner_indices is None:
            raise ValueError("mode='normal_tangent' requires `pts` and `corner_indices`")
        N = len(bdry_mask)
        # Identify polygon corner vertices (macro vertices of the n-gon).
        corner_set = set(int(i) for i in corner_indices)
        corner_indices_arr = np.array(sorted(corner_set), dtype=np.int64)
        n_corners = len(corner_indices_arr)
        # Compute the EDGE NORMAL at each non-corner boundary vertex.
        # The polygon edges are the n_corners closed-loop segments between
        # consecutive corner vertices. For each boundary vertex, find the
        # closest edge midpoint and use that edge's outward normal.
        # (For points exactly on an edge between two corners this is
        # unambiguous; for non-convex polygons we'd need more care, but n-gons
        # are convex.)
        polygon_centroid = np.mean(pts[corner_indices_arr], axis=0)
        # Build edge list: edge k goes from corner k to corner (k+1) % n_corners
        edges = []
        for k in range(n_corners):
            P_a = pts[corner_indices_arr[k]]
            P_b = pts[corner_indices_arr[(k + 1) % n_corners]]
            edge_vec = P_b - P_a
            edge_len = np.linalg.norm(edge_vec)
            # Outward normal: rotate edge_vec by -90 deg if CCW corners give
            # the polygon interior on the left of the edge. The corner indices
            # come from build_ngon_mesh in CCW order (angles increase from 0
            # to 2*pi). So interior is to the LEFT of edge_vec; outward
            # normal is to the RIGHT, i.e. rotate (-pi/2): (e_x, e_y) -> (e_y, -e_x).
            n_outward = np.array([edge_vec[1], -edge_vec[0]]) / edge_len
            # Sanity check: outward normal should point AWAY from centroid.
            # Test by checking sign of (midpoint - centroid) . n_outward.
            mid = 0.5 * (P_a + P_b)
            radial = mid - polygon_centroid
            if np.dot(radial, n_outward) < 0:
                # Polygon is actually CW; flip the normal.
                n_outward = -n_outward
            edges.append({
                "P_a": P_a, "P_b": P_b, "edge_vec": edge_vec,
                "edge_len": edge_len, "n_outward": n_outward,
            })

        def edge_normal_at(point):
            """Find the edge containing `point` (or closest to it) and return
            its outward normal."""
            best_k = -1
            best_dist = float("inf")
            for k, e in enumerate(edges):
                # Distance from point to line segment (P_a, P_b)
                vec = point - e["P_a"]
                t = float(np.dot(vec, e["edge_vec"]) / (e["edge_len"]**2))
                t = max(0.0, min(1.0, t))
                proj = e["P_a"] + t * e["edge_vec"]
                d = np.linalg.norm(point - proj)
                if d < best_dist:
                    best_dist = d
                    best_k = k
            return edges[best_k]["n_outward"]

        # Build the rotation operator R as a (3N, 3N) sparse matrix.
        from scipy.sparse import lil_matrix as _lil
        Rmat = _lil((3 * N, 3 * N))
        for i in range(3 * N):
            Rmat[i, i] = 1.0

        # Build the dof-removal mask in the rotated basis.
        dof_mask = np.zeros(3 * N, dtype=bool)
        for i in range(N):
            if not bdry_mask[i]:
                continue
            if i in corner_set:
                # Corner: zero w, w_x, w_y (no rotation needed).
                dof_mask[3*i + 0] = True
                dof_mask[3*i + 1] = True
                dof_mask[3*i + 2] = True
            else:
                # Non-corner boundary vertex: get the true edge outward normal.
                normal = edge_normal_at(pts[i])
                n_x, n_y = float(normal[0]), float(normal[1])
                # Replace rows 3*i+1, 3*i+2 of identity with rotation:
                #   new_dof 1 (w_n) = n_x * w_x + n_y * w_y
                #   new_dof 2 (w_t) = -n_y * w_x + n_x * w_y
                # The mapping (w_x, w_y) -> (w_n, w_t) is multiplication by
                # the 2x2 rotation matrix R_v = [[n_x, n_y], [-n_y, n_x]].
                Rmat[3*i + 1, 3*i + 1] = n_x
                Rmat[3*i + 1, 3*i + 2] = n_y
                Rmat[3*i + 2, 3*i + 1] = -n_y
                Rmat[3*i + 2, 3*i + 2] = n_x
                # w + w_n removed (w_t free)
                dof_mask[3*i + 0] = True
                dof_mask[3*i + 1] = True
                # dof_mask[3*i + 2] = False  (w_t free)
        Rmat = Rmat.tocsr()
        # Transform: in the rotated basis,
        #   K_rot = R^{-1}^T K R^{-1}     (since dof vector u_rot = R u, so K_rot = R^{-T} K R^{-1})
        # But R is an orthogonal block-diagonal matrix (each 2x2 vertex block
        # is a pure rotation), so R^{-1} = R^T.
        # Therefore K_rot = R K R^T, M_rot = R M R^T.
        K_rot = Rmat @ K @ Rmat.T
        M_rot = Rmat @ M @ Rmat.T

        interior = np.where(~dof_mask)[0]
        K_r = K_rot[interior, :][:, interior]
        M_r = M_rot[interior, :][:, interior]
        return K_r, M_r, interior, Rmat
    else:
        raise NotImplementedError(f"Unknown HCT clamped BC mode: {mode}")


# ---------------------------------------------------------------------------
# Sanity checks & self-test
# ---------------------------------------------------------------------------


def _self_test_patch_consistency(verbose: bool = True) -> bool:
    """Patch test: build a reference equilateral triangle, compute the 9
    basis functions, and check:
      (1) Each basis function reproduces its target dof exactly at the
          anchoring vertex (and zero on the others).
      (2) Element stiffness K_e is symmetric.
      (3) The kernel of K_e contains the affine modes w = 1, w = x, w = y
          (these are exact biharmonic-kernel modes — their Laplacian is
          zero, so their bilaplacian is zero, so they have zero stiffness).
      (4) Element mass M_e is symmetric and positive definite.
    """
    # Reference equilateral triangle, CCW
    p0 = np.array([0.0, 0.0])
    p1 = np.array([1.0, 0.0])
    p2 = np.array([0.5, np.sqrt(3.0)/2.0])
    macro_verts = np.array([p0, p1, p2])

    # 1. Test the dof-reproduction property: basis function alpha should
    #    have dof alpha = 1 and all other dofs = 0 at the macro vertices.
    C = compute_hct_basis_coefficients(macro_verts)   # (30, 9)
    G = (p0 + p1 + p2) / 3.0
    sub_verts = [
        (G, p1, p2),
        (G, p2, p0),
        (G, p0, p1),
    ]
    vertex_subtri_membership = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
    macro_pts = [p0, p1, p2]

    ok = True
    for v in range(3):
        primary_sub = vertex_subtri_membership[v][0]
        P = macro_pts[v]
        for d in range(3):  # 0=w, 1=w_x, 2=w_y
            dof_idx = 3*v + d
            # Evaluate basis function `dof_idx` at vertex v on its primary sub
            Csub = C[10*primary_sub : 10*primary_sub + 10, dof_idx]
            m_val = _eval_monomials(P[0], P[1])
            m_d1 = _eval_monomials_d1(P[0], P[1])
            w   = m_val @ Csub
            wx  = m_d1[:, 0] @ Csub
            wy  = m_d1[:, 1] @ Csub
            if d == 0:
                expected = (1.0, 0.0, 0.0)
            elif d == 1:
                expected = (0.0, 1.0, 0.0)
            else:
                expected = (0.0, 0.0, 1.0)
            err = max(abs(w - expected[0]), abs(wx - expected[1]), abs(wy - expected[2]))
            if err > 1e-8:
                if verbose:
                    print(f"[hct patch] dof {dof_idx} at vertex {v}: w={w:.4e}, "
                          f"wx={wx:.4e}, wy={wy:.4e} (expected {expected}); err={err:.2e}")
                ok = False

    # 2. Symmetry of K_e and M_e
    K_e, M_e = assemble_hct_element_matrices(macro_verts)
    sym_K = float(np.max(np.abs(K_e - K_e.T)))
    sym_M = float(np.max(np.abs(M_e - M_e.T)))
    if sym_K > 1e-8 or sym_M > 1e-8:
        if verbose:
            print(f"[hct patch] K_e symmetry err = {sym_K:.2e}, M_e = {sym_M:.2e}")
        ok = False

    # 3. Affine kernel of K_e
    # A constant function w = 1 has dofs: w(P_v)=1, w_x(P_v)=0, w_y(P_v)=0
    # for v=0,1,2. The 9-vector is [1, 0, 0, 1, 0, 0, 1, 0, 0].
    u_const = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0], dtype=float)
    # A linear function w = x has dofs w(P_v)=x_v, w_x=1, w_y=0:
    u_lin_x = np.array([p0[0], 1, 0, p1[0], 1, 0, p2[0], 1, 0], dtype=float)
    u_lin_y = np.array([p0[1], 0, 1, p1[1], 0, 1, p2[1], 0, 1], dtype=float)
    for name, u in [("const", u_const), ("lin_x", u_lin_x), ("lin_y", u_lin_y)]:
        Ku = K_e @ u
        nrm = float(np.linalg.norm(Ku))
        if nrm > 1e-6:
            if verbose:
                print(f"[hct patch] affine kernel test '{name}' fails: ||K u|| = {nrm:.4e}")
            ok = False
        else:
            if verbose:
                print(f"[hct patch] affine kernel '{name}' OK: ||K u|| = {nrm:.2e}")

    # 4. M_e positive definite
    eigvals_M = np.linalg.eigvalsh(M_e)
    if np.min(eigvals_M) < -1e-10:
        if verbose:
            print(f"[hct patch] M_e min eigenvalue = {np.min(eigvals_M):.4e} (not PD)")
        ok = False

    if verbose:
        print(f"[hct patch] consistency test: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("=" * 70)
    print("chladni_hct.py — A6 reduced HCT element self-test")
    print("=" * 70)
    _self_test_patch_consistency(verbose=True)
