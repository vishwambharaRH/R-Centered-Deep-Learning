"""R-localization error vs. downstream P/T delineation (paper Section 4.7, Table 7).

Port of the "Reviewer 5" analysis in ``notebooks/ml2-completion77 (1)(8).ipynb``:
cell 73 (per-record R-peak audit), cells 76-77 (Spearman correlations), with
two deliberate corrections that are documented in ``results/README.md``.

Per record (one row of the notebook's ``r5_impact`` table):

R-error measures (cell 73 ``r_match_detailed``, 100 ms = 25-sample tolerance):

- ``total_r_errors``      = FP + FN
- ``missed_r_rate``       = FN / annotated R peaks       (= 1 - R sensitivity)
- ``false_positive_r_rate`` = FP / detected R peaks      (= 1 - R PPV)
- ``r_timing_error_ms``   = MEDIAN absolute timing error of matched peaks

  The two rate formulas are not written down in any saved notebook cell; they
  are inferred from the cell 76 output, where each rate's Spearman rho is the
  exact negative of R sensitivity's / R PPV's rho for every outcome.
  The paper's "R timing error" is the median, not the mean, timing error.

Downstream outcomes (sample-wise, the per-record pattern of the notebook's
cell 23): per-class F1 over all windows of that record, flattened.

- ``p_f1``     = F1 of class P only
- ``t_f1``     = F1 of class T only
- ``macro_f1`` = macro F1 over Background, P and T. The paper labels this
  column "P/T Macro F1", but Background is included.

Corrections relative to the published Table 7:

1. Record set. Cell 77 rebuilt the LUDB split with
   ``RandomState(17).permutation`` and treated the FIRST 20 records as the
   adaptation set. ``train_test_split(test_size=180, random_state=17)``, which
   made the real split (``data/splits/``), puts the first 180 into the TEST
   set. The published "180 untouched test records" therefore contain all 20
   adaptation records. ``ludb_records_for_table7('test', ...)`` uses the real
   test split; ``'published'`` reproduces the published record set.
2. Records with no annotated P waves (e.g. arrhythmias such as atrial
   fibrillation) get P F1 = 0 by construction: any predicted P sample is a
   false positive. ``reference_p_waves`` counts annotated P waves per record so
   correlations can also be reported on records that have P waves.
"""
import numpy as np
from scipy.stats import spearmanr

R_TOLERANCE_SAMPLES = 25  # 100 ms at 250 Hz
LUDB_SPLIT_SEED = 17
LUDB_ADAPTATION_FRACTION = 0.10

ERROR_MEASURES = {
    'total_r_errors': 'Total R errors',
    'missed_r_rate': 'Missed R rate',
    'false_positive_r_rate': 'False-positive R rate',
    'r_timing_error_ms': 'R timing error',
}
OUTCOMES = {'p_f1': 'p_f1', 't_f1': 't_f1', 'macro_f1': 'pt_macro_f1'}


def r_error_measures(tp, fp, fn, abs_timing_errors_ms):
    """One record's R-error measures, as defined in the module docstring."""
    annotated = tp + fn
    detected = tp + fp
    return {
        'r_tp': int(tp),
        'r_fp': int(fp),
        'r_fn': int(fn),
        'total_r_errors': int(fp + fn),
        'missed_r_rate': fn / annotated if annotated else float('nan'),
        'false_positive_r_rate': fp / detected if detected else float('nan'),
        'r_timing_error_ms': float(np.median(abs_timing_errors_ms)) if len(abs_timing_errors_ms) else float('nan'),
    }


def per_class_f1(y_true, y_pred, class_index):
    """F1 of one class over flattened arrays; 0.0 when the class is absent from both.

    Equivalent to ``sklearn.metrics.f1_score(y_true, y_pred, labels=[c],
    average='macro', zero_division=0)`` as used in the notebooks.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    tp = int(np.sum((y_true == class_index) & (y_pred == class_index)))
    fp = int(np.sum((y_true != class_index) & (y_pred == class_index)))
    fn = int(np.sum((y_true == class_index) & (y_pred != class_index)))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def record_sample_f1(y_true, y_pred):
    """Per-record sample-wise P F1, T F1 and three-class macro F1."""
    per_class = [per_class_f1(y_true, y_pred, c) for c in (0, 1, 2)]
    return {'p_f1': per_class[1], 't_f1': per_class[2], 'macro_f1': float(np.mean(per_class))}


def ludb_records_for_table7(record_set, all_records, test_records):
    """Which LUDB records Table 7 is computed on.

    ``'test'``      the real 180 held-out test records (``data/splits/ludb_test.txt``).
    ``'published'`` the record set the published Table 7 actually used
                    (notebook cell 77): includes all 20 adaptation records and
                    omits 20 test records. Use only to reproduce the paper.
    """
    if record_set == 'test':
        return sorted(test_records, key=int)
    if record_set == 'published':
        ordered = np.array(sorted(str(r) for r in all_records))
        shuffled = np.random.RandomState(LUDB_SPLIT_SEED).permutation(ordered)
        n_adapt = int(round(LUDB_ADAPTATION_FRACTION * len(ordered)))
        return sorted(shuffled[n_adapt:].tolist(), key=int)
    raise ValueError(f"record_set must be 'test' or 'published', got {record_set!r}")


def spearman_correlation_table(records_df, error_columns=ERROR_MEASURES, outcome_columns=OUTCOMES):
    """One row per error measure: Spearman rho, two-sided p and n for each outcome.

    Records where either value is missing (e.g. no matched R peak, so no timing
    error) are dropped pair-wise, as in the notebook.
    """
    import pandas as pd

    rows = []
    for error_column, error_label in error_columns.items():
        row = {'r_error_measure': error_label}
        for outcome_column, outcome_label in outcome_columns.items():
            pair = records_df[[error_column, outcome_column]].apply(pd.to_numeric, errors='coerce')
            pair = pair[np.isfinite(pair).all(axis=1)]
            if len(pair) >= 3:
                rho, p_value = spearmanr(pair[error_column], pair[outcome_column])
            else:
                rho, p_value = float('nan'), float('nan')
            row[f'{outcome_label}_spearman_rho'] = round(float(rho), 4)
            row[f'{outcome_label}_p_value'] = float(p_value)
            row[f'{outcome_label}_p_value_sig'] = significance_code(p_value)
            row[f'{outcome_label}_n'] = int(len(pair))
        rows.append(row)
    return pd.DataFrame(rows)


def significance_code(p_value):
    if not np.isfinite(p_value):
        return ''
    if p_value < 0.001:
        return '***'
    if p_value < 0.01:
        return '**'
    if p_value < 0.05:
        return '*'
    return ''
