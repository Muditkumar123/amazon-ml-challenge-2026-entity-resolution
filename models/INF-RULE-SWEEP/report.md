# Independent Endgame Inference Audit

## Implementation Audit

Bug found: **NO**.

The implementation applies raw V4 score >= 0.65, raises the cut to 0.85 exactly when Stage-1 < 0.5, then drops every claim to a target with multiple accepted S1 claimants. It groups by S1 after a stable descending score sort, emits empty strings for no-match S1s, and the independent full-cache replay is bit-for-bit equivalent at the ordered row level. S2 and S3 receive identical logic. The only caveat is evaluative: subset-only LEGACY ownership cannot see claimants outside LEGACY, while test ownership is population-wide; the prior all-train ownership audit shows this effect is negligible, not a decoder bug.

The independent 88.7M-row replay exactly reproduced the frozen ordered TSV. Gate removals: 21,550; contested claims removed: 812; final edges: 5,844,516. No emitted target is duplicated.

## Selected FIT Rules

| Rule | FIT choice | FIT delta | Eligible for cascade |
|---|---|---:|---|
| Source thresholds | S2=0.62, S3=0.61 | +0.00000362 vs FIT-global | False |
| Margin veto | width=0.07,margin=0.05 | +0.00000021 | False |
| Numeric veto | name>=99,addr<0.30,primary | -0.00063177 | False |
| Rescue | full_postal_addr60_p20 | +0.00000200 | False |
| Singleton safeguard | tiny_margin<0.01_top<0.75 | +0.00000000 | False |

## LEGACY Check

| Rule | Macro F0.5 | Delta | FP removed | TP lost | TP rescued | FP added |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 0.990187659 | +0.000000000 | 0 | 0 | 0 | 0 |
| SOURCE_THRESHOLDS | 0.990169301 | -0.000018358 | 0 | 0 | 81 | 35 |
| MARGIN_VETO | 0.990187659 | +0.000000000 | 0 | 0 | 0 | 0 |
| NUMERIC_VETO | 0.989606276 | -0.000581383 | 2 | 305 | 0 | 0 |
| RESCUE | 0.990187659 | +0.000000000 | 0 | 0 | 0 | 0 |
| SINGLETON_SAFEGUARD | 0.990187659 | +0.000000000 | 0 | 0 | 0 | 0 |

## Conclusion

The FIT-eligible cascade scores 0.990187659 on LEGACY (+0.000000000 vs frozen base). Promotion decision: **NO**.

The frozen FIT-selected cascade does not meet the LEGACY/LOCO promotion bar; no test file was generated.

LOCO rule deltas other than the separately persisted V4 source-threshold result are evaluated on the persisted source-only V3+CE disagreement-gate score. Exact per-pair V4 LOCO scores were not persisted, and this audit correctly refused to retrain their source-only specialist/blend.
