"""Boundary-level (onset/offset) delineation error (paper Section 4.5, Table 5).

Port of the boundary summary in ``PQRST_mapping/notebooks/trainingLoopForCOLAB.ipynb``,
cell 16 (``boundary_summary``), whose saved output is
``reviewer2_artifacts/reviewer4_boundary_results.csv``.

Boundary errors exist only for events matched by ``event_metrics.match_events``
(centre distance <= 25 samples), so Table 5 complements Table 4's event
counts rather than replacing them. Errors from all matched events of all 180
test records are POOLED per (seed, wave, boundary) before summarising; the
MAE is not an average of per-record MAEs.

Signed error = predicted boundary - reference boundary, in ms
(positive = predicted later, negative = predicted earlier).
"""
import numpy as np
import pandas as pd


def summarize_boundary_errors(boundary_events_df, group_columns=('seed', 'wave', 'boundary')):
    """Table 5: per group, mean signed error, SD (ddof=1), MAE, median absolute error, min, max, count."""
    rows = []
    for keys, group in boundary_events_df.groupby(list(group_columns)):
        errors = group['error_ms'].to_numpy(dtype=float)
        row = dict(zip(group_columns, keys if isinstance(keys, tuple) else (keys,)))
        row.update({
            'mean_error_ms': float(errors.mean()),
            'sd_ms': float(errors.std(ddof=1)) if len(errors) > 1 else 0.0,
            'mae_ms': float(np.abs(errors).mean()),
            'median_ae_ms': float(np.median(np.abs(errors))),
            'min_ms': float(errors.min()),
            'max_ms': float(errors.max()),
            'matched_events': int(len(errors)),
        })
        rows.append(row)
    return pd.DataFrame(rows)
