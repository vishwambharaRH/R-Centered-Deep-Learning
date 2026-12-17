# Results

All files here are machine-readable and correspond directly to tables in the
paper. Unless noted otherwise, all evaluation is on the 180-record LUDB
held-out test set (`data/splits/ludb_test.txt`).

| File | Paper reference |
| --- | --- |
| `ablation/matched_ablation_A0_A4.csv` | Table 2 — matched A0-A4 ablation |
| `developmental/R1_R6_summary.csv` | Table 3 — R1-R6 developmental configurations |
| `event_level/event_metrics.csv` | Table 4 — event-level P/T delineation (R6 adapted, seeds 1-3) |
| `boundary_level/boundary_metrics.csv` | Table 5 — P/T boundary MAE in ms (R6 adapted, matched events only) |
| `r_peak/r_peak_audit.csv` | Table 6 — independent R-peak detector audit |
| `correlations/r_error_correlations.csv` | Table 7 — Spearman correlations, R-localization error vs. downstream F1 (as published; see Known issues) |
| `qualitative_difficult_records.csv` | Section 4.8 — records with severe R-detection error and P F1 = 0 (as published; see Known issues) |

## Where each published number comes from

Every value in the paper was traced to the saved output of the notebook cell
that produced it. Notebooks named here are in `notebooks/` unless marked
PQRST_mapping, the team's development repository.

| Paper item | Produced by | How it is computed |
| --- | --- | --- |
| Table 2 | `reviewer3_matched_metrics_(2)…ipynb`, cells 52–53 | Sample-wise macro F1 (Background, P, T) over pooled windows of the 180 test records; mean ± SD over seeds 1–3 |
| Table 3 | PQRST_mapping `notebooks/experimentalModel2.ipynb`, cell 78 | Sample-wise macro F1; one training run per configuration |
| Tables 4, 5 | PQRST_mapping `notebooks/trainingLoopForCOLAB.ipynb`, cell 16 (`reviewer2_artifacts/reviewer4_*.csv`) | See "Tables 4 and 5" below |
| Table 6 | `ml2-completion77 (1)(8).ipynb`, cell 73 | Mean of per-record sensitivity, PPV, F1 and timing error over all 105 QTDB / 200 LUDB records |
| Table 7, Section 4.8 | `ml2-completion77 (1)(8).ipynb`, cells 76–77 | See "Table 7" below |

## Regenerating each table

| Table | Command | Status |
| --- | --- | --- |
| 2 | `scripts/reproduce_all_results.py` (trains A0–A4) | Same pipeline as the notebook; not yet re-run end to end |
| 4, 5 | `scripts/generate_event_boundary_report.py --run 1 <ckpt> --run 2 <ckpt> --run 3 <ckpt> …` | Code verified against the notebook (below); needs the R6 adapted checkpoints to run |
| 6 | `scripts/generate_r_peak_audit.py` | Run on the real data; reproduces the paper exactly |
| 7, 4.8 | `scripts/generate_correlation_analysis.py --config <cfg> --checkpoint <ckpt> --records test` | Code verified against the notebook (below); needs a checkpoint to run |

Regenerated outputs are written to `results/regenerated/`, so the committed
reference tables are never overwritten. Each script prints a comparison with
the published values.

### Tables 4 and 5

Port of the notebook code that produced the published numbers
(`src/analysis/event_metrics.py`, `boundary_metrics.py`, `reconstruction.py`):

1. **Model:** R6 adapted (`configs/developmental/R6.yaml`), seeds 1–3 — not A4,
   and not Table 3's single R6 run.
2. **Full-record reconstruction:** R-centred windows overlap, so each 10 s
   record's window predictions are combined by a per-sample majority vote;
   samples no window covers are Background.
3. **Events** are runs of consecutive P (or T) samples. Reference and
   predicted events are matched one-to-one by the distance between their
   **centres**, within 25 samples (100 ms), closest pairs first.
4. **Table 4** sums TP / FP / FN over the 180 records per seed, then computes
   sensitivity, PPV and F1. **Table 5** pools the signed onset / offset errors
   of all matched events per seed, wave and boundary (MAE of the pooled errors).

Verification without the data: the ported functions give identical results
to the notebook's own functions on thousands of random records, and running
the new aggregation code on the notebook's saved per-record outputs
reproduces every value of the published Tables 4 and 5 exactly.

### Table 6

Per-record values are averaged across records. A record with no matched R
peak (TP = 0, LUDB record 90) has no F1 and is left out of the F1 mean, as in
the notebook. This gives the published F1 exactly (QTDB 0.9804, LUDB 0.8800);
pooling counts across records instead would give 0.9824 / 0.8815.

### Table 7

Per record: R-error measures from the Pan–Tompkins audit (total errors =
FP + FN; missed R rate = FN / annotated; false-positive R rate = FP / detected;
R timing error = **median** absolute timing error), and sample-wise P F1,
T F1 and three-class macro F1 of the model's predictions on that record's
windows. Spearman correlations are computed across records.

## Known issues in the published Table 7 and Section 4.8

The paper can no longer be changed; these are documented here and corrected
in the scripts.

1. **Wrong record set.** Notebook cell 77 rebuilt the LUDB split with
   `RandomState(17).permutation` and took the first 20 records as the
   adaptation set. The real split (`train_test_split(test_size=180,
   random_state=17)`) puts the first 180 into the test set. The published
   Table 7 therefore uses 160 test records plus all 20 adaptation records
   (2, 4, 35, 37, 48, 54, 74, 75, 85, 104, 105, 108, 114, 119, 127, 134, 136,
   150, 156, 160), not "the same 180 untouched test records". Record 74 in
   Section 4.8 is an adaptation record. The R-peak side is unaffected (the
   detector is not trained). `--records test` (default) uses the real test
   set; `--records published` reproduces the published set.
2. **P F1 = 0 can mean "no P waves annotated".** LUDB records 90 and 93 have
   no annotated P waves, so any predicted P sample makes their P F1 = 0. They
   do not show P waves lost because of R-peak errors. Arrhythmic records tend
   to have both more R-detection errors and no P waves, so the script also
   reports Table 7 on records with at least one annotated P wave, and lists
   `reference_p_waves` per record.
3. **Model not recorded.** The per-record table the correlations were
   computed from (`r5_impact`) is not built in any saved notebook cell, so
   the model behind the published per-record F1 values is undocumented (its
   name points to R5).
4. **Column name.** Table 7's "P/T Macro F1" is the macro F1 over Background,
   P and T.

## Other notes

- **R1/R5 vs. R6/A4:** R1 and R5 evaluate directly on all 200 LUDB records
  (no adaptation), while R6/A4 adapt on 20 records and evaluate on the
  remaining 180. These two protocols are not directly comparable — see
  `configs/developmental/R5.yaml` and Section 4.3 of the paper.
- **Two evaluation units:** sample-wise F1 (Tables 2, 3, 7) is computed on
  windows; event and boundary metrics (Tables 4, 5) on reconstructed records.
- **Significance codes** in `r_error_correlations.csv`: `*` p<0.05, `**`
  p<0.01, `***` p<0.001 (two-sided Spearman).
