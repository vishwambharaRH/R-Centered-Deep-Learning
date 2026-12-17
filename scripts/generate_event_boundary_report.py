#!/usr/bin/env python3
"""Regenerate Tables 4 (event level) and 5 (boundary level) of the paper.

Reproduces ``PQRST_mapping/notebooks/trainingLoopForCOLAB.ipynb`` cell 16, which
produced the published numbers (saved as ``reviewer4_event_results.csv`` and
``reviewer4_boundary_results.csv``):

- model: R6 adapted (``configs/developmental/R6.yaml``), seeds 1-3;
- records: the 180 LUDB test records (``data/splits/ludb_test.txt``);
- each record's window predictions are vote-reconstructed into one full-record
  prediction (``src/analysis/reconstruction.py``);
- P and T events are matched one-to-one by centre distance <= 25 samples
  (``src/analysis/event_metrics.py``);
- Table 4 sums TP/FP/FN over records per seed; Table 5 pools signed boundary
  errors of all matched events per seed, wave and boundary.

Usage (one --run per seed; normalization recomputed from QTDB training data):
    python scripts/generate_event_boundary_report.py \
        --run 1 checkpoints/R6_adapted_seed1.pt \
        --run 2 checkpoints/R6_adapted_seed2.pt \
        --run 3 checkpoints/R6_adapted_seed3.pt \
        --ludb-dir /path/to/ludb/1.0.1/data --qtdb-dir /path/to/qtdb/1.0.0

Outputs go to results/regenerated/event_boundary/ (the committed reference
tables are not overwritten), and the script prints a comparison against
results/event_level/event_metrics.csv and results/boundary_level/boundary_metrics.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.event_metrics import evaluate_wave, summarize_events, SAMPLING_RATE_HZ  # noqa: E402
from src.analysis.boundary_metrics import summarize_boundary_errors  # noqa: E402
from src.analysis.reconstruction import load_ludb_full_record, predict_full_record  # noqa: E402
from src.training.checkpoints import load_config, load_model, read_split, resolve_normalization  # noqa: E402


def evaluate_seed(seed, checkpoint, cfg, args, device):
    post = cfg['window']['post_r']
    use_time_channel = cfg['window'].get('temporal_position_channel', False)
    mean, std = resolve_normalization(cfg, checkpoint, args.train_mean, args.train_std, args.norm_json, args.qtdb_dir)
    print(f'seed {seed}: {checkpoint} | normalization mean={mean:.6f} std={std:.6f}')
    model = load_model(cfg, checkpoint, device)

    test_records = read_split('ludb_test.txt')
    adaptation_records = set(read_split('ludb_adaptation.txt'))
    assert len(test_records) == 180 and adaptation_records.isdisjoint(test_records)

    record_rows, boundary_rows = [], []
    for index, record_name in enumerate(sorted(test_records), 1):  # string order, as in the notebook
        ecg, labels, windows, offsets = load_ludb_full_record(record_name, args.ludb_dir, post)
        prediction = predict_full_record(model, windows, offsets, len(ecg), mean, std, post, use_time_channel, device)
        assert len(prediction) == len(labels)
        for class_index in (1, 2):
            row, errors = evaluate_wave(labels, prediction, class_index, SAMPLING_RATE_HZ)
            row.update({'seed': seed, 'record': record_name})
            record_rows.append(row)
            boundary_rows.extend({**error, 'seed': seed, 'record': record_name} for error in errors)
        if index % 30 == 0:
            print(f'  {index}/{len(test_records)} records')
    return record_rows, boundary_rows


def compare(regenerated, reference_path, keys, columns, tolerance):
    if not reference_path.exists():
        return
    reference = pd.read_csv(reference_path)
    merged = reference.merge(regenerated, on=keys, suffixes=('_paper', '_regenerated'))
    print(f'\nComparison with {reference_path.relative_to(ROOT)}:')
    worst = 0.0
    for column in columns:
        difference = (merged[f'{column}_regenerated'] - merged[f'{column}_paper']).abs()
        merged[f'{column}_abs_diff'] = difference
        worst = max(worst, float(difference.max()))
    print(merged.to_string(index=False))
    verdict = 'MATCHES the paper' if worst <= tolerance else 'DIFFERS from the paper'
    print(f'Largest absolute difference: {worst:.4g} -> {verdict} (tolerance {tolerance})')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'developmental' / 'R6.yaml',
                        help='Model config (default: R6, the model behind the published Tables 4 and 5).')
    parser.add_argument('--run', nargs=2, action='append', required=True, metavar=('SEED', 'CHECKPOINT'),
                        help='A seed and its checkpoint; repeat once per seed.')
    parser.add_argument('--ludb-dir', required=True, type=Path)
    parser.add_argument('--qtdb-dir', type=Path, default=None,
                        help='Recompute QTDB-training normalization statistics from raw QTDB.')
    parser.add_argument('--norm-json', type=Path, default=None)
    parser.add_argument('--train-mean', type=float, default=None)
    parser.add_argument('--train-std', type=float, default=None)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results' / 'regenerated' / 'event_boundary')
    args = parser.parse_args()

    import torch

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    record_rows, boundary_rows = [], []
    for seed, checkpoint in args.run:
        rows, errors = evaluate_seed(int(seed), Path(checkpoint), cfg, args, device)
        record_rows.extend(rows)
        boundary_rows.extend(errors)

    per_record = pd.DataFrame(record_rows)
    boundary_events = pd.DataFrame(boundary_rows)
    events = summarize_events(per_record)                      # Table 4
    boundaries = summarize_boundary_errors(boundary_events)    # Table 5

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_record.to_csv(args.out_dir / 'event_per_record.csv', index=False)
    boundary_events.to_csv(args.out_dir / 'boundary_events.csv', index=False)
    events.to_csv(args.out_dir / 'event_metrics.csv', index=False)
    boundaries.to_csv(args.out_dir / 'boundary_metrics.csv', index=False)

    print('\nTable 4 - event level (counts summed over the 180 test records):')
    print(events.round(4).to_string(index=False))
    print('\nTable 5 - boundary level (errors pooled over matched events):')
    print(boundaries.round(2).to_string(index=False))

    events_for_compare = events[['seed', 'wave', 'sensitivity', 'ppv', 'f1']]
    compare(events_for_compare, ROOT / 'results' / 'event_level' / 'event_metrics.csv',
            ['seed', 'wave'], ['sensitivity', 'ppv', 'f1'], tolerance=5e-5)
    boundaries_for_compare = boundaries.assign(boundary=boundaries['boundary'].str.lower())[
        ['seed', 'wave', 'boundary', 'mae_ms']]
    compare(boundaries_for_compare, ROOT / 'results' / 'boundary_level' / 'boundary_metrics.csv',
            ['seed', 'wave', 'boundary'], ['mae_ms'], tolerance=0.005)
    print(f'\nWrote {args.out_dir}')


if __name__ == '__main__':
    main()
