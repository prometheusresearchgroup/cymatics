# Test Description — Engine 2 (Faraday on 3D Torus) Per-Element Pilot, 5 Elements

**Test ID:** ENG2-PE-PILOT-5
**Date locked:** 2026-05-26 (pre-coding, pre-data)
**Engine:** Engine 2 — analytic toroidal eigenmodes + chiral decomposition (substrate_b_faraday_phase2.py provides the engine context; this pilot bypasses its inherited |η|² Fourier doubling bug by computing chirality directly from eigenmodes)
**Audit doc:** `Time Ledger Theory/Applications/Cymatics/audit/BUILD_LOG_engine2_faraday_2026-05-26.txt`
**Protocol:** `[Test Description First]` (measure twice, cut once) + `[Audit Protocol]`

## 1. Scope

Run Engine 2 over the same 5 representative elements (H, C, Fe, Au, U) used for the Engine 1 pilot, but on a **toroidal water surface** (R_major=8cm, r_minor=1.5cm, h=2cm) — the cipher's locked 3D-coupling substrate from `per_element_signatures.json`. For each cipher-predicted (m_u, m_v) pair, compute the matching toroidal eigenmode (analytic — torus is fully periodic, no FEM needed), form the cipher L(s)/R(s)/O(x) chiral decomposition, render, and test against the cipher's 3D-emergent-chirality prediction.

## 2. Critical context — what this test discriminates

Engine 1 (Chladni 2D plate) produced **5 mutual confirmations with the cipher's 2D outer reading** — including \|L\|² − \|R\|² = 0.00 exactly (no chirality dominance at 2D, as cipher predicts) and 4 broad catalog-identity classes for 118 elements with 61 elements (Ce-Og) sharing identical signatures.

Per `internal_spiral_geometry.txt` and the user's 2026-05-26 clarification, the cipher predicts:
> "There is no handed dominance in 2D. Dominance only happens in 3D space as 2D opens up it is forced into a chirality."

Engine 2 uses a **toroidal surface — a 2-manifold embedded in 3D space with TWO independent angular dimensions (toroidal u + poloidal v)**. This is dimensionally intermediate between Engine 1's flat disk (1 angular direction) and Engine 3's full fluid volume. The Engine 2 test discriminates whether:

- (a) **3D-emergent chirality manifests at the 2-manifold-embedded-in-3D level** (torus shows non-zero L/R asymmetry, Group 4 degeneracy breaks)
- (b) **3D-emergent chirality requires full fluid volume** (torus looks like Engine 1 — zero asymmetry, identical Au/U signatures — and only Engine 3 will show the prediction)

Either result is informative; neither is "the cipher failed."

## 3. Inputs (LOCKED)

### 3.1 Elements

Same 5 as Engine 1 pilot: H (Z=1), C (Z=6), Fe (Z=26), Au (Z=79), U (Z=92). Au and U share an identical cipher catalog `[(1,0), (1,2), (3,0), (3,2), (5,0), (5,2), (7,0), (7,2)]` and produced identical Engine 1 signatures — they are the load-bearing Group 4 degeneracy-break test.

### 3.2 Torus geometry (cipher-locked)

- R_major = 0.08 m (toroidal radius, major axis)
- r_minor = 0.015 m (poloidal radius, minor axis)
- depth_h = 0.020 m (water depth on surface)
- Material: water (ρ=998, σ=0.0728, μ=1e-3)
- These match `per_element_signatures.json` and the cymatic_discovery_simulator design lock.

### 3.3 Eigenmode basis

Toroidal surface is fully periodic in (u, v) ∈ [0, 2π) × [0, 2π) — no boundary, no FEM needed. Modes are pure trigonometric:

  η_cos_cos(u, v) = cos(m_u · u) · cos(m_v · v)
  η_sin_cos(u, v) = sin(m_u · u) · cos(m_v · v)
  η_cos_sin(u, v) = cos(m_u · u) · sin(m_v · v)
  η_sin_sin(u, v) = sin(m_u · u) · sin(m_v · v)

Wavenumber k² = (m_u/R_major)² + (m_v/r_minor)² (flat-torus approximation per cymatic_discovery_simulator).
Natural frequency ω² = (g·k + σ·k³/ρ) · tanh(k·h) (gravity-capillary dispersion, finite depth).

### 3.4 Mapping rule (LOCKED before any data extraction)

Cipher's `(m_u, m_v)` IS interpreted as the torus eigenmode label directly:
- m_u → toroidal mode (number of nodes around the major axis)
- m_v → poloidal mode (number of nodes around the minor axis)

This matches the cipher's per-element signature definition. NO drive frequency is applied — pure eigenmode + chiral-decomposition test, analogous to Engine 1 pilot.

### 3.5 Chiral decomposition

L(s) and R(s) wind around the **toroidal axis (u)** — that's the cipher's "spiral around the C_potential" direction. Per cipher mode:

  ψ_L,k = (η_cos_cos + i·η_sin_cos) / √2   = e^(+i·m_u·u) · cos(m_v·v) / √2     # CCW toroidal = L(s)
  ψ_R,k = (η_cos_cos − i·η_sin_cos) / √2   = e^(−i·m_u·u) · cos(m_v·v) / √2     # CW toroidal = R(s)
  O(x)_k = ψ_L,k + ψ_R,k                  = √2 · cos(m_u·u) · cos(m_v·v)        # standing wave

Per element (cipher catalog superposition):
  L_total = Σ_k ψ_L,k
  R_total = Σ_k ψ_R,k
  O_total = Re(L_total + R_total)

### 3.6 Render grid

(u, v) sampled on a 256×128 rectangular grid (u ∈ [0, 2π), v ∈ [0, 2π)). Two rendering views per element:

- **Unfolded (u, v) plane**: rectangular plot, sharper detail
- **3D torus surface**: parametric `(R + r·cos(v)) · (cos(u), sin(u), 0) + r·(0, 0, sin(v))` with color = O(x) field, for intuitive view

## 4. Pre-registered predictions (LOCKED — pre-data)

### P1 (load-bearing) — All cipher modes have matching torus eigenmodes
The torus, being fully periodic, supports ALL (m_u, m_v) integer pairs as eigenmodes. P1 = trivially PASS by construction. The interesting verdict is whether the eigenmode INDEXING matches cipher's (m_u, m_v) labels with no off-by-one or convention mismatch.

**PASS** if all 30 cipher modes (H=2 + C=4 + Fe=6 + Au=8 + U=10 = 30) map to torus eigenmodes with correct (m_u, m_v).

### P2 (load-bearing) — 3D-emergent chirality manifests
The cipher predicts that chirality dominance EMERGES when 2D opens into 3D. The torus is dimensionally intermediate.

**PASS** if max \|L\|² − \|R\|² > 0.01 (1% of peak intensity) for at least one of the 5 elements. **HONEST NEGATIVE** if all 5 elements produce identically zero asymmetry (which would say: 2-manifold-embedded-in-3D is still effectively 2D for chirality purposes; full fluid volume is required).

### P3 (load-bearing) — Group 4 degeneracy breaks
On Engine 1, Au and U produced IDENTICAL O(x) signatures (same cipher catalog → same 2D-outer-layer reading). On Engine 2, if 3D adds channels beyond the 2D 4-class limit, Au and U should begin to look distinguishable.

**PASS** if RMS difference between Au and U O(x) fields > 5% of peak. **HONEST NEGATIVE** if Au and U look identical (within numerical floor).

### P4 (informative — not pass/fail)
Winding direction of chirality vortex per element. Catalog progression analysis: does the dominant winding direction shift across the 4 Engine-1 groups when run on Engine 2?

### Cluster verdict gates

- **STRONG VALIDATION**: P1 + P2 + P3 all PASS — Engine 2 produces 3D-emergent chirality AND breaks heavy-element degeneracy. Cipher's 3D prediction fully confirmed at this substrate.
- **MODERATE**: P1 + P2 PASS, P3 FAIL — chirality emerges but Group 4 degeneracy persists (cipher's dimensional axis splits chirality from per-element distinction).
- **PARTIAL**: P1 + P3 PASS, P2 FAIL — Group 4 breaks but no L/R asymmetry (degeneracy break comes from a different mechanism than chirality, contradicting one prediction).
- **HONEST NEGATIVE**: ≤1 of P2/P3 PASS — Engine 2 looks like Engine 1 — torus substrate is effectively 2D for these observables. Full fluid volume (Engine 3) required for cipher's 3D-emergent predictions.
- **PIPELINE FAIL**: engine errors / pipeline issues prevent extraction.

## 5. Outputs

Per element under `Time Ledger Theory/Cipher/v13/analyses/elements/<NNN>_<sym>/engine2_faraday_torus_pilot/`:

- `unfolded_uv.png` — (u, v) rectangular plot, 6 panels: L intensity, L phase, R intensity, R phase, O(x), |L|²−|R|² asymmetry
- `torus_3d.png` — 3D parametric torus surface colored by O(x)
- `summary.json` — per-element: cipher catalog, found-mode count, L/R asymmetry max+rms, dominant mode at toroidal mid-circumference

Plus top-level aggregator under `Time Ledger Theory/Cipher/v13/analyses/engine2_faraday_torus_pilot_5elem/`:

- `pilot_summary.json` — cluster verdict + per-element rollups
- `pilot_report.md` — human-readable cluster report
- `cross_element_O_x_gallery.png` — 5 elements side-by-side (matching Engine 1 gallery format for direct comparison)

## 6. What this test does NOT do

- Does NOT drive the torus at cipher frequencies (drive-resonance test deferred — eigenmode geometry comparison first)
- Does NOT use the broken `substrate_b_faraday_phase2.py` |η|² observable (bypassed via direct eigenmode chiral decomposition)
- Does NOT use the Mathieu integration (deferred — would be a drive-resonance test, not eigenmode comparison)
- Does NOT scale to 118 elements until pilot verdict is in
- Does NOT make claims about cipher reading accuracy on the basis of HONEST_NEGATIVE — that just means the toroidal 2-manifold isn't the right substrate dimension for cipher's 3D-emergent prediction

## 7. Compute budget

- Analytic eigenmodes (no FEM solve): ~milliseconds per element
- Render per element: ~5 sec for 256×128 unfolded plot + 3D torus view
- Total pilot runtime: ~30 sec for all 5 elements + aggregator + cross-element gallery

## 8. Discipline anchors

- This pre-reg locked: 2026-05-26 BEFORE any code runs
- Engine 2 audit reference: `BUILD_LOG_engine2_faraday_2026-05-26.txt` (notes the inherited |η|² doubling bug — explicitly bypassed in this pilot)
- Three-engine architecture: `THREE_ENGINE_ARCHITECTURE_2026-05-26.md`
- Engine 1 comparison reference: `cipher_2D_outer_layer_chladni_match_2026_05_26.md`
- Cipher framework basis: `internal_spiral_geometry.txt` (STRUCTURAL CLARIFICATIONS 2026-05-25) + user 2026-05-26 chirality clarification

## 9. Honest contrarian framing (pre-locked)

The most likely HONEST NEGATIVE failure mode is P2 FAIL: even though the torus is embedded in 3D, the eigenmode basis on a 2-manifold is still pure-trigonometric and the cipher catalog superposition will preserve L/R symmetry by construction (the analytic forms `e^(+i m_u u) cos(m_v v)` and `e^(−i m_u u) cos(m_v v)` have identical |ψ|² by domain symmetry). If P2 FAILS, the implication is:
- Torus surface is dimensionally "2D-like" for chirality purposes
- Cipher's "3D forces chirality" prediction requires full fluid volume (Engine 3) with internal-flow degrees of freedom NOT accessible on a 2-manifold surface
- Engine 2 reads a refined 2D outer layer (more channels than a disk via the second angular direction), but doesn't cross into 3D-coupling territory
- The three-engine dimensional architecture would need refining: Chladni 2D outer → Torus 2D refined → Basilisk full 3D

This is a structurally important falsifier — pre-locked here so the post-data interpretation cannot drift toward fitting.
