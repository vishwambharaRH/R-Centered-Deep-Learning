"""Event-level P/T wave evaluation (paper Section 4.4, Table 4).

This is a port of the evaluation that produced Table 4 in the paper:
``PQRST_mapping/notebooks/trainingLoopForCOLAB.ipynb``, cell 16 ("Reviewer 4"),
whose saved outputs are ``reviewer2_artifacts/reviewer4_event_results.csv``.

Method, exactly as in that notebook:

- Evaluation runs on ONE continuous label sequence per record. Window-level
  predictions are first stitched back into a full-record prediction
  (``src/analysis/reconstruction.py``). Stacked windows must never be
  flattened and treated as one sequence: R-centred windows overlap, so that
  would count the same P or T wave several times and cut waves at window edges.
- An event is a maximal run of consecutive samples of one class.
- Reference and predicted events are matched one-to-one by the distance
  between their CENTRES, ``(onset + offset) / 2``, within 25 samples
  (100 ms at 250 Hz). All candidate pairs are sorted by
  ``(distance, reference index, predicted index)`` and accepted closest-first,
  skipping any event that is already matched.
- TP = matched pairs, FP = unmatched predictions, FN = unmatched references.
  For Table 4, counts are summed over all records of a seed first, and
  sensitivity / PPV / F1 are computed from those totals.
- A rate whose denominator is zero is reported as 0.0 (the notebook's
  ``reviewer4_safe_rate``), not NaN.
"""
import numpy as np

MATCH_TOLERANCE_SAMPLES = 25  # 100 ms at 250 Hz
SAMPLING_RATE_HZ = 250.0
WAVE_NAMES = {1: 'P', 2: 'T'}


def _as_sequence(labels):
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(
            f'Expected one continuous label sequence (1-D), got shape {labels.shape}. '
            'Reconstruct the full record first (src/analysis/reconstruction.py); '
            'overlapping R-centred windows must not be flattened into one sequence.'
        )
    return labels


def extract_events(labels, class_index):
    """Return ``[(onset, offset), ...]`` for every run of ``class_index`` (both ends inclusive)."""
    labels = _as_sequence(labels)
    positions = np.flatnonzero(labels == class_index)
    if not len(positions):
        return []
    breaks = np.flatnonzero(np.diff(positions) != 1)
    onsets = np.concatenate(([positions[0]], positions[breaks + 1]))
    offsets = np.concatenate((positions[breaks], [positions[-1]]))
    return [(int(onset), int(offset)) for onset, offset in zip(onsets, offsets)]


def event_center(event):
    onset, offset = event
    return (onset + offset) / 2.0


def match_events(reference_events, predicted_events, tolerance=MATCH_TOLERANCE_SAMPLES):
    """One-to-one centre-distance matching, closest pairs first.

    Returns a list of ``(reference_index, predicted_index)`` pairs.
    """
    candidates = []
    for reference_index, reference in enumerate(reference_events):
        reference_center = event_center(reference)
        for predicted_index, predicted in enumerate(predicted_events):
            distance = abs(event_center(predicted) - reference_center)
            if distance <= tolerance:
                candidates.append((distance, reference_index, predicted_index))
    candidates.sort()
    matched_references, matched_predictions, matches = set(), set(), []
    for _, reference_index, predicted_index in candidates:
        if reference_index in matched_references or predicted_index in matched_predictions:
            continue
        matched_references.add(reference_index)
        matched_predictions.add(predicted_index)
        matches.append((reference_index, predicted_index))
    return matches


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def rates_from_counts(tp, fp, fn):
    """Sensitivity, PPV and F1 from event counts (F1 = harmonic mean of PPV and sensitivity)."""
    sensitivity = safe_rate(tp, tp + fn)
    ppv = safe_rate(tp, tp + fp)
    f1 = safe_rate(2.0 * ppv * sensitivity, ppv + sensitivity)
    return sensitivity, ppv, f1


def evaluate_wave(reference_labels, predicted_labels, class_index,
                  sampling_rate_hz=SAMPLING_RATE_HZ, tolerance=MATCH_TOLERANCE_SAMPLES):
    """Evaluate one wave class on one record.

    Returns ``(row, boundary_errors)``:

    - ``row``: event counts and rates for this record, plus the record's onset
      and offset MAE in ms (NaN when nothing matched).
    - ``boundary_errors``: one dict per matched event and boundary with the
      signed error ``predicted - reference`` in samples and ms
      (positive = predicted later than the reference).
    """
    wave = WAVE_NAMES[class_index]
    reference_events = extract_events(reference_labels, class_index)
    predicted_events = extract_events(predicted_labels, class_index)
    matches = match_events(reference_events, predicted_events, tolerance)

    boundary_errors = []
    for reference_index, predicted_index in matches:
        reference = reference_events[reference_index]
        predicted = predicted_events[predicted_index]
        for boundary, position in (('Onset', 0), ('Offset', 1)):
            error_samples = predicted[position] - reference[position]
            boundary_errors.append({
                'wave': wave,
                'boundary': boundary,
                'error_samples': int(error_samples),
                'error_ms': error_samples / sampling_rate_hz * 1000.0,
            })

    tp = len(matches)
    fp = len(predicted_events) - tp
    fn = len(reference_events) - tp
    sensitivity, ppv, f1 = rates_from_counts(tp, fp, fn)

    def record_mae(boundary):
        errors = [abs(e['error_ms']) for e in boundary_errors if e['boundary'] == boundary]
        return float(np.mean(errors)) if errors else float('nan')

    row = {
        'wave': wave,
        'reference': len(reference_events),
        'predicted': len(predicted_events),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'sensitivity': sensitivity,
        'ppv': ppv,
        'f1': f1,
        'onset_mae_ms': record_mae('Onset'),
        'offset_mae_ms': record_mae('Offset'),
    }
    return row, boundary_errors


def summarize_events(per_record_df, group_columns=('seed', 'wave')):
    """Table 4: sum event counts over records, then compute sensitivity / PPV / F1."""
    totals = (per_record_df
              .groupby(list(group_columns), as_index=False)[['reference', 'predicted', 'tp', 'fp', 'fn']]
              .sum())
    rates = totals.apply(lambda row: rates_from_counts(row['tp'], row['fp'], row['fn']), axis=1)
    totals['sensitivity'] = [r[0] for r in rates]
    totals['ppv'] = [r[1] for r in rates]
    totals['f1'] = [r[2] for r in rates]
    return totals
