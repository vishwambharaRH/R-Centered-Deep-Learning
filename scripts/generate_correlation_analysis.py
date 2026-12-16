#!/usr/bin/env python3
"""Regenerate Table 7 (R-localization error vs. P/T delineation) and Section 4.8.

Reproduces the "Reviewer 5" analysis in ``notebooks/ml2-completion77 (1)(8).ipynb``
(cells 73, 76 and 77); definitions are in ``src/analysis/correlation_analysis.py``.

For each LUDB record:
1. R-peak audit: Pan-Tompkins peaks vs. annotated QRS ('N') fiducials,
   one-to-one within 25 samples -> total R errors, missed R rate,
   false-positive R rate, median R timing error.
2. Downstream: the model predicts every R-centred window of the record;
   P F1, T F1 and three-class macro F1 are computed sample-wise over them.
3. Spearman correlations across records between 1 and 2.

Record sets (--records):
  test       (default) the real 180 held-out test records, as the paper intends.
  published  the record set the published Table 7 actually used. Its
             notebook cell rebuilt the split incorrectly and included all 20
             adaptation records. Use only to reproduce the published numbers.

Which model produced the published per-record F1 values is not recorded in
any saved notebook (the input table ``r5_impact`` is never built in a saved
cell); its name points to R5 (configs/developmental/R5.yaml). Pass the model
you want to analyse with --config and --checkpoint.

Usage:
    python scripts/generate_correlation_analysis.py \
        --config configs/developmental/R5.yaml --checkpoint best_ml2_r5_post320.pth \
        --ludb-dir /path/to/ludb/1.0.1/data --qtdb-dir /path/to/qtdb/1.0.0

Outputs go to results/regenerated/correlations_<records>/:
  per_record.csv                         one row per record (R errors, F1s, annotated P waves)
  r_error_correlations.csv               Table 7 on all records of the set
  r_error_correlations_with_p_waves.csv  Table 7 on records with >= 1 annotated P wave
  difficult_records.csv                  Section 4.8: P F1 = 0, sorted by R errors
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.correlation_analysis import (  # noqa: E402
    R_TOLERANCE_SAMPLES, ludb_records_for_table7, r_error_measures, record_sample_f1, spearman_correlation_table,
)
from src.analysis.event_metrics import extract_events  # noqa: E402
from src.analysis.qualitative_analysis import summarize_qualitative_cases  # noqa: E402
from src.preprocessing.load_ludb import list_ludb_records, load_ludb_signal  # noqa: E402
from src.preprocessing.normalization import apply  # noqa: E402
from src.preprocessing.windowing import PRE, create_windows, time_channel  # noqa: E402
from src.r_peak.matching import match_r_peaks, reference_r_peaks  # noqa: E402
from src.r_peak.pan_tompkins import pan_tompkins_r_peaks  # noqa: E402
from src.training.checkpoints import load_config, load_model, read_split, resolve_normalization  # noqa: E402
from src.training.train import predict  # noqa: E402

FS = 250.0


def r_audit(record_name, ludb_dir):
    """Cell 73: the audit runs on the float64 lead-II signal, resampled to 250 Hz."""
    path = str(ludb_dir / record_name)
    record = wfdb.rdrecord(path)
    signal = resample_poly(record.p_signal[:, record.sig_name.index('ii')], up=1, down=2)
    detected = pan_tompkins_r_peaks(signal, int(FS))
    annotated = reference_r_peaks(wfdb.rdann(path, 'ii'), sample_scale=0.5)
    matched, fp, fn, signed_errors = match_r_peaks(detected, annotated, R_TOLERANCE_SAMPLES)
    abs_errors_ms = np.abs(signed_errors) * 1000.0 / FS
    return r_error_measures(len(matched), len(fp), len(fn), abs_errors_ms)


def downstream(record_name, ludb_dir, model, cfg, mean, std, device):
    post = cfg['window']['post_r']
    ecg, labels, _ = load_ludb_signal(record_name, ludb_dir)
    windows, window_labels = create_windows(ecg, labels, pan_tompkins_r_peaks(ecg, FS), post)
    reference_p_waves = len(extract_events(labels, 1))
    if not len(windows):
        return {'p_f1': np.nan, 't_f1': np.nan, 'macro_f1': np.nan,
                'reference_p_waves': reference_p_waves, 'windows': 0}
    features = apply(windows, mean, std)
    if cfg['window'].get('temporal_position_channel', False):
        features = time_channel(features, pre=PRE, post=post)
    else:
        features = features[:, None]
    predictions = predict(model, features, device)
    return {**record_sample_f1(window_labels, predictions),
            'reference_p_waves': reference_p_waves, 'windows': int(len(windows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--ludb-dir', required=True, type=Path)
    parser.add_argument('--records', choices=['test', 'published'], default='test')
    parser.add_argument('--qtdb-dir', type=Path, default=None,
                        help='Recompute QTDB-training normalization statistics from raw QTDB.')
    parser.add_argument('--norm-json', type=Path, default=None)
    parser.add_argument('--train-mean', type=float, default=None)
    parser.add_argument('--train-std', type=float, default=None)
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()

    import torch

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mean, std = resolve_normalization(cfg, args.checkpoint, args.train_mean, args.train_std,
                                      args.norm_json, args.qtdb_dir)
    model = load_model(cfg, args.checkpoint, device)

    adaptation_records = read_split('ludb_adaptation.txt')
    records = ludb_records_for_table7(args.records, list_ludb_records(args.ludb_dir), read_split('ludb_test.txt'))
    leaked = sorted(set(records) & set(adaptation_records), key=int)
    print(f'{len(records)} records ({args.records}); adaptation records included: {len(leaked)} {leaked}')

    rows = []
    for index, record_name in enumerate(records, 1):
        rows.append({'record': record_name,
                     **r_audit(record_name, args.ludb_dir),
                     **downstream(record_name, args.ludb_dir, model, cfg, mean, std, device),
                     'in_adaptation_set': record_name in adaptation_records})
        if index % 30 == 0:
            print(f'  {index}/{len(records)} records')
    per_record = pd.DataFrame(rows)

    table_all = spearman_correlation_table(per_record)
    with_p = per_record[per_record['reference_p_waves'] > 0]
    table_with_p = spearman_correlation_table(with_p)
    difficult = summarize_qualitative_cases(per_record, adaptation_records=adaptation_records)

    out_dir = args.out_dir or ROOT / 'results' / 'regenerated' / f'correlations_{args.records}'
    out_dir.mkdir(parents=True, exist_ok=True)
    per_record.to_csv(out_dir / 'per_record.csv', index=False)
    table_all.to_csv(out_dir / 'r_error_correlations.csv', index=False)
    table_with_p.to_csv(out_dir / 'r_error_correlations_with_p_waves.csv', index=False)
    difficult.to_csv(out_dir / 'difficult_records.csv', index=False)

    rho_columns = ['r_error_measure'] + [c for c in table_all.columns if c.endswith(('_rho', '_sig'))]
    print(f'\nTable 7 - all {len(per_record)} records:')
    print(table_all[rho_columns].to_string(index=False))
    print(f'\nTable 7 - {len(with_p)} records with at least one annotated P wave '
          f'({len(per_record) - len(with_p)} records without P waves excluded):')
    print(table_with_p[rho_columns].to_string(index=False))
    print('\nSection 4.8 - records with P F1 = 0, most R errors first:')
    print(difficult.head(15).to_string(index=False))

    reference_path = ROOT / 'results' / 'correlations' / 'r_error_correlations.csv'
    if args.records == 'published' and reference_path.exists():
        reference = pd.read_csv(reference_path)
        merged = reference.merge(table_all, on='r_error_measure', suffixes=('_paper', '_regenerated'))
        print(f'\nComparison with {reference_path.relative_to(ROOT)} (published record set):')
        for outcome in ('p_f1', 't_f1', 'pt_macro_f1'):
            merged[f'{outcome}_abs_diff'] = (merged[f'{outcome}_spearman_rho_regenerated']
                                             - merged[f'{outcome}_spearman_rho_paper']).abs()
        print(merged[['r_error_measure'] + [c for c in merged.columns if c.endswith('_abs_diff')]].to_string(index=False))
    print(f'\nWrote {out_dir}')


if __name__ == '__main__':
    main()
