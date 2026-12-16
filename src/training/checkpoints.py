"""Shared helpers for the analysis scripts: splits, model checkpoints, normalization stats."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_split(name):
    """Record ids from ``data/splits/<name>``, e.g. ``ludb_test.txt``."""
    return [line.strip() for line in (ROOT / 'data' / 'splits' / name).read_text().splitlines() if line.strip()]


def build_model(cfg, device):
    from ..models.cnn_bilstm import RPeakGuidedML2, RPeakTimeML2

    models = {'RPeakGuidedML2': RPeakGuidedML2, 'RPeakTimeML2': RPeakTimeML2}
    architecture = cfg['model']['architecture'].split(' ')[0]
    return models[architecture]().to(device)


def load_model(cfg, checkpoint_path, device):
    """Build the config's architecture and load a checkpoint into it, in eval mode.

    Accepts both checkpoint formats used in this project: a plain
    ``state_dict`` (``scripts/train_ablation.py``, reviewer3 notebook) and a dict
    with a ``model_state_dict`` key (the Colab training loop that produced the
    R6 adapted checkpoints for Tables 4 and 5). Only load checkpoints you trust:
    if the safe ``weights_only`` load fails, this falls back to a full unpickle.
    """
    import torch

    try:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:  # older checkpoints that store extra Python objects next to the weights
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model = build_model(cfg, device)
    model.load_state_dict(state)
    model.eval()
    return model


def resolve_normalization(cfg, checkpoint_path=None, train_mean=None, train_std=None,
                          norm_json=None, qtdb_dir=None):
    """QTDB-training mean/std used to normalize inputs, from the first source available.

    1. ``train_mean`` / ``train_std`` given explicitly.
    2. ``norm_json``, or the ``<experiment>_seed<N>_norm.json`` written next to a
       checkpoint by ``scripts/train_ablation.py`` (A4 reuses A3's file).
    3. ``qtdb_dir``: recompute from the QTDB training split with the config's
       window, exactly as the notebooks did (``X_train.mean()``, ``X_train.std()``).
    """
    if train_mean is not None and train_std is not None:
        return float(train_mean), float(train_std)

    candidates = [Path(norm_json)] if norm_json else []
    if checkpoint_path is not None:
        match = re.match(r'(.+)_seed(\d+)\.pth?$', Path(checkpoint_path).name)
        if match:
            experiment, seed = match.group(1), match.group(2)
            if experiment == 'A4':
                experiment = cfg.get('training', {}).get('base_checkpoint', 'A3')
            candidates.append(Path(checkpoint_path).parent / f'{experiment}_seed{seed}_norm.json')
    for candidate in candidates:
        if candidate.exists():
            norm = json.loads(candidate.read_text())
            return float(norm['mean']), float(norm['std'])

    if qtdb_dir is not None:
        from ..preprocessing.load_qtdb import qtdb_record
        from ..preprocessing.normalization import fit
        from ..preprocessing.windowing import build_partition

        post = cfg['window']['post_r']
        X_train, _, _, _ = build_partition(read_split('qtdb_train.txt'), qtdb_record, post, Path(qtdb_dir))
        return fit(X_train)

    raise FileNotFoundError(
        'No normalization statistics found. Pass --train-mean/--train-std, --norm-json, '
        'or --qtdb-dir to recompute them from the QTDB training split.'
    )


def load_config(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())
