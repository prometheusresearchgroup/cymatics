# Engine 1 Chladni per-element pilot — cluster report

**Pilot ID:** ENG1-PE-PILOT-5
**Run date:** 2026-05-26 20:34:40 UTC
**Pre-reg:** tests/test_engine1_chladni_per_element_5elem_2026-05-26.md
**Engine:** Engine 1 (Chladni 2D plate) — chladni_ngon_fem.py

## Cluster verdict — **HONEST_NEGATIVE**

- P1 (all modes found): 3/5 elements PASS — cluster FAIL
- P2 (mean residual < π/8): 5/5 elements PASS — cluster PASS
- P3 (null battery beat ≥80%): 0/5 elements PASS — cluster FAIL

## Per-element

| Z | Sym | cipher_modes | found | missing | mean_resid° | P1 | P2 | P3_frac |
|---|---|---|---|---|---|---|---|---|
| 1 | H | 2 | 2 | 0 | 0.00 | ✓ | ✓ | 0% |
| 6 | C | 4 | 4 | 0 | 0.00 | ✓ | ✓ | 50% |
| 26 | Fe | 6 | 6 | 0 | 0.00 | ✓ | ✓ | 67% |
| 79 | Au | 8 | 7 | 1 | 0.00 | ✗ | ✓ | 71% |
| 92 | U | 8 | 7 | 1 | 0.00 | ✗ | ✓ | 71% |
