# Validation V2 and EXP-005 Independent Audit

## Verdict

Validation V2 is correctly constructed and EXP-005A-E form a controlled nested scale ladder. All independently recomputed saved-prediction metrics match the pipeline exactly. AUDIT_V2 was used only for the two predeclared frozen finalists; there is no evidence FINAL_GATE_V2 was scored.

## Split Manifest

| Role | S1 | India | US | Singletons | Mean matches |
|---|---:|---:|---:|---:|---:|
| FIT_POOL | 1,765,458 | 706,551 | 1,058,907 | 98,598 (0.055848) | 3.461170 |
| LEGACY_DEV_V1 | 50,000 | 19,920 | 30,080 | 2,757 (0.055140) | 3.455200 |
| AUDIT_V2 | 100,000 | 40,045 | 59,955 | 5,594 (0.055940) | 3.463280 |
| FINAL_GATE_V2 | 291,363 | 116,672 | 174,691 | 16,298 (0.055937) | 3.462097 |

All pairwise role overlaps are zero; union = 2,206,821. The saved manifest equals the independent deterministic rebuild: `True`. LEGACY_DEV_V1 exactly equals historical `val_dev`; AUDIT_V2 plus FINAL_GATE_V2 exactly equals the previously untouched validation remainder.

Exact match-count, source-pattern, and stratum counts are in the JSON report. The largest AUDIT_V2 vs FINAL_GATE_V2 share difference is 0.0841 percentage points; no material imbalance was found.

## EXP-005 Metrics

| Experiment | Train S1 | Macro F0.5 | Macro P | Macro R | Pair P | Pair R | Singleton | India | US |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-005A | 100,000 | 0.955395592764 | 0.975050769841 | 0.914518785714 | 0.983626497006 | 0.912798101412 | 0.930721799057 | 0.934986953642 | 0.968910888353 |
| EXP-005B | 250,000 | 0.958123500876 | 0.978092214286 | 0.915430634921 | 0.986940205154 | 0.913359573975 | 0.940152339499 | 0.938742465878 | 0.970958282032 |
| EXP-005C | 500,000 | 0.959267794672 | 0.978462579365 | 0.918233095238 | 0.987140389281 | 0.916213243806 | 0.943779470439 | 0.940050146877 | 0.971994375260 |
| EXP-005D | 1,000,000 | 0.960238522328 | 0.979148119048 | 0.919617730159 | 0.987756551647 | 0.917625607780 | 0.945593035909 | 0.941062673370 | 0.972937422303 |
| EXP-005E | 1,765,458 | 0.960807754062 | 0.978446119048 | 0.923459674603 | 0.986584663409 | 0.922036351007 | 0.939426913312 | 0.942437031856 | 0.972973471693 |

Every listed value has independent-minus-pipeline discrepancy exactly `0.0`.

### Frozen AUDIT_V2

| Experiment | Macro F0.5 | India F0.5 | US F0.5 |
|---|---:|---:|---:|
| EXP-005A | 0.954868684283 | 0.934206381571 | 0.968669400021 |
| EXP-005E | 0.960735613910 | 0.941865648669 | 0.973339195897 |

Full FIT_POOL minus 100k on AUDIT_V2: macro `+0.005866929627`, India `+0.007659267098`, US `+0.004669795877`.

Legacy marginal gains are +0.002728, +0.001144, +0.000971, and +0.000569. The curve shows clear diminishing returns but is not saturated. EXP-005C/D/E hit the 6,000-round cap, so no unmeasured full-data score is extrapolated.

## Cache And Controls

The all-S1 cache reproduces all 4,028,051 historical EXP-003 rows across 56 columns with no differences. Candidate/feature construction is query-local, subset filtering occurs after construction, and labels are attached only after candidate/features are generated. All five rungs use the same cache signature, blocking, 52 features, LightGBM structure, early-stopping policy, and threshold procedure. Samples and their independently reconstructed early-stopping partitions are nested and match the reports.

Cache signatures respond to blocking semantics, hash dimension, normalization, cache layout, blocking-code version, and feature version. Residual caveat: code behavior is represented by manual version constants rather than a source fingerprint, so version bumps must be enforced.

`python -m unittest discover -s tests -v`: 29 tests passed.

## Protocol Discipline

Only EXP-005A and EXP-005E have AUDIT_V2 prediction files. Their model hashes and frozen thresholds match the pre-AUDIT freeze record, and the freeze commit predates both files. Blocking/features stayed frozen. FINAL_GATE_V2 has not been scored according to all retained artifacts and code paths inspected.
