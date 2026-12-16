"""Per-record and aggregate R-peak detector audit (paper Section 4.6, Table 6)."""
import numpy as np

from .matching import match_r_peaks


def record_f1(tp, fp, fn):
    """Per-record F1 as in notebook cell 73 (``r_match_detailed``): undefined (NaN) when TP = 0."""
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else float('nan')


def audit_record(detected, reference, sampling_rate_hz, tolerance=25):
    """One record's sensitivity / PPV / F1 / mean timing error (ms) for the R-peak detector."""
    matched_pairs, fp, fn, timing_errors = match_r_peaks(detected, reference, tolerance)
    tp = len(matched_pairs)
    sensitivity = tp / len(reference) if len(reference) else float('nan')
    ppv = tp / len(detected) if len(detected) else float('nan')
    f1 = record_f1(tp, len(fp), len(fn))
    ms_per_sample = 1000.0 / sampling_rate_hz
    mean_timing_error_ms = float(np.mean(np.abs(timing_errors)) * ms_per_sample) if len(timing_errors) else float('nan')
    return {
        'tp': tp, 'fp': len(fp), 'fn': len(fn),
        'sensitivity': sensitivity, 'ppv': ppv, 'f1': f1,
        'mean_timing_error_ms': mean_timing_error_ms,
    }


def aggregate_audit(per_record_rows):
    """Aggregate a per-record audit into the dataset-level summary (paper Table 6).

    Every column is the mean of the per-record values, as in notebook cell 73
    (``ml2-completion77``), which produced Table 6. Records where a value is
    undefined are skipped: in particular a record with no matched R peak
    (TP = 0) has no F1 and does not enter the F1 mean. This reproduces the
    paper exactly (F1: QTDB 0.9804, LUDB 0.8800). Pooling TP/FP/FN across
    records instead would give 0.9824 / 0.8815.
    """
    import pandas as pd
    df = pd.DataFrame(per_record_rows)
    per_record_f1 = [record_f1(tp, fp, fn) for tp, fp, fn in zip(df['tp'], df['fp'], df['fn'])]
    return {
        'sensitivity': float(df['sensitivity'].mean()),
        'ppv': float(df['ppv'].mean()),
        'f1': float(pd.Series(per_record_f1, dtype=float).mean()),
        'mean_timing_error_ms': float(df['mean_timing_error_ms'].mean()),
    }
