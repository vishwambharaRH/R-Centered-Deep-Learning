"""Per-record qualitative / error analysis (paper Section 4.8).

Lists records whose P-wave F1 is 0, sorted by total R-detection errors, as in
the "15 records with highest R-detector error" output of the notebook's cell 76.

Read P F1 = 0 together with ``reference_p_waves``: a record with no annotated P
waves (for example an arrhythmia without normal P waves) scores P F1 = 0 as soon
as the model predicts any P sample, so P F1 = 0 there does not mean the model
lost P waves that were present. Records 90 and 93, two of the three examples in
the paper, have no annotated P waves.
"""


def flag_difficult_records(per_record_df, p_f1_col='p_f1', r_error_col='total_r_errors', p_f1_threshold=0.0):
    """Rows with P F1 at/below ``p_f1_threshold``, sorted by R errors (descending)."""
    difficult = per_record_df[per_record_df[p_f1_col] <= p_f1_threshold].copy()
    return difficult.sort_values(r_error_col, ascending=False)


def summarize_qualitative_cases(per_record_df, adaptation_records=(), **kwargs):
    difficult = flag_difficult_records(per_record_df, **kwargs)
    summary = difficult[['record', 'p_f1', 't_f1', 'total_r_errors', 'reference_p_waves']].copy()
    summary['in_adaptation_set'] = summary['record'].astype(str).isin({str(r) for r in adaptation_records})
    summary['note'] = summary['reference_p_waves'].map(
        lambda n: 'No annotated P waves: P F1 = 0 by construction' if n == 0
        else 'P waves annotated but none matched by the model')
    return summary
