"""Full-record reconstruction of window predictions (used for paper Tables 4 and 5).

Port of ``load_ludb_full_record`` and ``reconstruct_record_prediction`` from
``PQRST_mapping/notebooks/trainingLoopForCOLAB.ipynb``, cell 16.

The model predicts each R-centred window separately, and neighbouring windows
overlap. To evaluate events on a whole 10 s LUDB record, every sample gets one
vote per window that covers it; the class with the most votes wins (ties go to
the lower class index, as ``np.argmax`` does). Samples that no window covers
are set to Background (0).
"""
import numpy as np

from ..preprocessing.load_ludb import load_ludb_signal
from ..preprocessing.normalization import apply
from ..preprocessing.windowing import PRE, time_channel
from ..r_peak.pan_tompkins import pan_tompkins_r_peaks

NUM_CLASSES = 3


def load_ludb_full_record(record_name, ludb_dir, post, pre=PRE):
    """Return ``(ecg, labels, windows, offsets)`` for one LUDB record.

    ``offsets`` holds each window's ``(left, right)`` sample range in the
    record. Windows that would run off either end are dropped, exactly as in
    ``windowing.create_windows``.
    """
    ecg, labels, _ = load_ludb_signal(record_name, ludb_dir)
    r_peaks = pan_tompkins_r_peaks(ecg, 250.0)
    windows, offsets = [], []
    for r_peak in r_peaks:
        left, right = int(r_peak - pre), int(r_peak + post)
        if left >= 0 and right <= len(ecg):
            windows.append(ecg[left:right])
            offsets.append((left, right))
    if not windows:
        raise RuntimeError(f'No usable LUDB windows for record {record_name}')
    return ecg, labels, np.asarray(windows, dtype=np.float32), offsets


def vote_reconstruct(window_predictions, offsets, length, num_classes=NUM_CLASSES):
    """Majority-vote per-window class predictions into one prediction per sample."""
    window_predictions = np.asarray(window_predictions, dtype=np.int64)
    if len(window_predictions) != len(offsets):
        raise ValueError(f'{len(window_predictions)} window predictions for {len(offsets)} windows')
    votes = np.zeros((length, num_classes), dtype=np.int32)
    for prediction, (left, right) in zip(window_predictions, offsets):
        if prediction.shape != (right - left,):
            raise ValueError(f'Window prediction shape {prediction.shape} does not match window {left}:{right}')
        for class_index in range(num_classes):
            votes[left:right, class_index] += (prediction == class_index).astype(np.int32)
    reconstructed = np.zeros(length, dtype=np.int64)
    covered = votes.sum(axis=1) > 0
    reconstructed[covered] = votes[covered].argmax(axis=1)
    return reconstructed


def predict_full_record(model, windows, offsets, length, mean, std, post, use_time_channel, device, pre=PRE):
    """Normalize the windows with QTDB-training statistics, predict them, and vote-reconstruct the record."""
    from ..training.train import predict  # torch is only needed when a model is actually run

    features = apply(windows, mean, std)
    features = time_channel(features, pre=pre, post=post) if use_time_channel else features[:, None]
    window_predictions = predict(model, features, device)
    return vote_reconstruct(window_predictions, offsets, length)
