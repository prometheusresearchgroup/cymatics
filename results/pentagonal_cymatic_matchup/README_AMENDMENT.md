# ⚠️ AMENDMENT 2026-05-20 — pentagonal_cymatic_matchup

**This analysis output was re-evaluated in the pre-simulator-build audit pass of 2026-05-20.**

## Reclassification
**Status:** CIRCULAR

## What was wrong
Test A = coordinate identity acknowledged in scripts/pentagonal_cymatic_matchup.py lines 221-225 itself; 0.3° tolerance is pixel-grid resolution, not empirical noise

## Where to read the correction
- **Finding doc:** `../../findings/105_*.md` — see the AMENDMENT 2026-05-20 header at the top
- **Master analysis report:** `../../external_research/complete_analysis_report_pre_simulator_build_2026-05-20.md`
- **Test reversals catalog:** `../../external_research/test_reversals_master_catalog_2026-05-20.md`
- **Relevant audit detail:** `../../external_research/audit_false_positives_2026-05-20.md` (false_positives §2)

## Discipline
Per `[[feedback_falsifiers_are_direction_not_failure]]`, the original raw outputs in this directory are preserved unchanged. The corrected reading is in the linked finding doc and audit reports.

**Do not re-use these raw outputs in downstream work without reading the audit correction first.**

Project-brain protocols invoked: 
- `[Let the Data Speak — Getting It Right ≠ Being Right]` (id 107)
- `[Take the Time to Get It Right the First Time]` (id 108)
- `[Audit Protocol]` (id 1)
