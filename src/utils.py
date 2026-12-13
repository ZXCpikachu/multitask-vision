import json
import csv
import random
from pathlib import Path
import numpy as np
import torch
from .model import MultiTaskDetector

MAPPING = {1: 0, 2: 1, 3: 2, 6: 3, 8: 4}
NAMES = ['person', 'bicycle', 'car', 'bus', 'truck']


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding='utf8')


def table(path, rows):
    with open(path, 'w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна, выберите CPU')
    if name == 'cpu':
        torch.set_num_threads(min(6, torch.get_num_threads()))
    return torch.device(name)


def load(path, dev):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('mapping') != MAPPING or state.get('names') != NAMES:
        raise ValueError('Несовместимые категории checkpoint')
    model = MultiTaskDetector()
    model.load_state_dict(state['model'])
    return model.to(dev).eval(), state
