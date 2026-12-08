# Engine 2 (3D torus) per-element pilot — cluster report

**Date:** 2026-05-26 23:05:52 UTC
**Pre-reg:** tests/test_engine2_faraday_torus_per_element_5elem_2026-05-26.md
**Engine:** Engine 2 (Faraday on 3D torus, analytic eigenmodes + chiral decomp)

## Verdict: **HONEST_NEGATIVE**

- P1 (all modes found): PASS
- P2 (chirality asymmetry > 1% peak): FAIL
- P3 (Au-U RMS diff > 5% peak): FAIL (actual: 0.0000e+00%)

## Per-element

| Z | Sym | cipher modes | max \|L\|²-\|R\|² (% of peak) | dom toroidal m |
|---|---|---|---|---|
| 1 | H | 2 | 0.000e+00% | 1 |
| 6 | C | 4 | 0.000e+00% | 1 |
| 26 | Fe | 6 | 0.000e+00% | 3 |
| 79 | Au | 8 | 0.000e+00% | 5 |
| 92 | U | 8 | 0.000e+00% | 5 |
