import math
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

import train as train_module
from src.training import (COSINE_MIN, WARMUP_START, ModelEMA, ema_decay_at,
                          make_scheduler, schedule_factor, validate_training_config)
from src.utils import load


def test_cosine_schedule_and_group_ratios():
    cfg = dict(epochs=40, warmup_epochs=3, scheduler='cosine', ema_decay=0.0)
    validate_training_config(cfg)
    opt = torch.optim.SGD([
        dict(params=[nn.Parameter(torch.zeros(1))], lr=1e-3),
        dict(params=[nn.Parameter(torch.zeros(1))], lr=1e-4),
    ])
    schedule = make_scheduler(opt, cfg)
    assert isinstance(schedule, torch.optim.lr_scheduler.LambdaLR)
    factors = [schedule_factor(e, 40, 3) for e in range(40)]
    assert factors[0] == pytest.approx(WARMUP_START)
    assert factors[3] == pytest.approx(1.0)
    assert factors[-1] == pytest.approx(COSINE_MIN)
    assert all(a < b for a, b in zip(factors[:3], factors[1:4]))
    assert all(a > b for a, b in zip(factors[3:39], factors[4:40]))
    expected = COSINE_MIN + (1.0 - COSINE_MIN) * 0.5 * (
        1.0 + math.cos(math.pi * (20 - 3) / (40 - 1 - 3)))
    assert factors[20] == pytest.approx(expected)
    for epoch, factor in enumerate(factors):
        assert opt.param_groups[0]['lr'] == pytest.approx(1e-3 * factor)
        assert opt.param_groups[1]['lr'] == pytest.approx(1e-4 * factor)
        assert opt.param_groups[0]['lr'] / opt.param_groups[1]['lr'] == pytest.approx(10.0)
        schedule.step()
    assert opt.param_groups[0]['lr'] == pytest.approx(1e-3 * COSINE_MIN)


def test_cosine_no_warmup_and_step_unchanged():
    assert schedule_factor(0, 10, 0) == pytest.approx(1.0)
    assert schedule_factor(9, 10, 0) == pytest.approx(COSINE_MIN)
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    schedule = make_scheduler(opt, dict(epochs=20, scheduler='step'))
    assert isinstance(schedule, torch.optim.lr_scheduler.StepLR)
    assert schedule.step_size == 7 and schedule.gamma == .5
    for _ in range(7):
        schedule.step()
    assert opt.param_groups[0]['lr'] == pytest.approx(.5)


@pytest.mark.parametrize('cfg,match', [
    (dict(epochs=5, scheduler='linear'), 'scheduler'),
    (dict(epochs=5, scheduler='cosine', warmup_epochs=5), 'warmup_epochs'),
    (dict(epochs=5, scheduler='cosine', warmup_epochs=-1), 'warmup_epochs'),
    (dict(epochs=5, ema_decay=1.0), 'ema_decay'),
    (dict(epochs=5, ema_decay=-0.1), 'ema_decay'),
    (dict(epochs=0), 'epochs'),
])
def test_invalid_training_parameters(cfg, match):
    with pytest.raises(ValueError, match=match):
        validate_training_config(cfg)


def test_ema_decay_ramp():
    values = [ema_decay_at(.999, n) for n in range(1, 12000)]
    assert values[0] == pytest.approx(2 / 11)
    assert all(a <= b for a, b in zip(values, values[1:]))
    assert values[-1] == pytest.approx(.999)
    assert ema_decay_at(.5, 1000) == pytest.approx(.5)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)
        self.bn = nn.BatchNorm2d(1)
        self.register_buffer('count', torch.tensor(3, dtype=torch.long))
        self.register_buffer('mask', torch.zeros(1, dtype=torch.bool))

    def forward(self, x):
        return self.bn(self.conv(x))


def test_ema_update_buffers_and_frozen_deepcopy():
    torch.manual_seed(0)
    model = Tiny()
    ema = ModelEMA(model, 0.999)
    assert ema.module is not model
    assert not ema.module.training
    assert all(not p.requires_grad for p in ema.module.parameters())
    original = next(ema.module.parameters()).detach().clone()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    torch.testing.assert_close(next(ema.module.parameters()), original)
    with torch.no_grad():
        model.conv.weight.fill_(2.0)
        model.conv.bias.fill_(3.0)
        model.bn.weight.fill_(4.0)
        model.bn.bias.fill_(5.0)
        model.bn.running_mean.fill_(6.0)
        model.bn.running_var.fill_(7.0)
        model.count.fill_(11)
        model.mask.fill_(True)
    old = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
    ema.update(model)
    assert ema.updates == 1
    decay = ema_decay_at(.999, 1)
    assert decay == pytest.approx(2 / 11)
    target = ema.module.state_dict()
    for key, value in model.state_dict().items():
        if torch.is_floating_point(value):
            torch.testing.assert_close(target[key], old[key] * decay + value * (1 - decay))
        else:
            assert torch.equal(target[key], value)


def test_engine_ema_after_successful_step(tmp_path):
    from synthetic import generate
    from src.engine import epoch, loader
    from src.model import MultiTaskDetector

    class SkipScaler:
        def is_enabled(self):
            return False

        def scale(self, value):
            return value

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            pass

        def update(self):
            pass

    generate(tmp_path)
    cfg = dict(size=96, batch=4, workers=0, obj=1.0, box=2.0, cls=1.0,
               clip=5.0, prefetch_targets=False, amp=False)
    dev = torch.device('cpu')
    torch.manual_seed(0)
    model = MultiTaskDetector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=False, init_scale=1024)
    ema = ModelEMA(model, 0.5)
    before = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
    batches = loader(tmp_path, 'train', cfg, True)
    epoch(model, batches, cfg, dev, optimizer, scaler, ema=ema)
    assert ema.updates == len(batches) == 1
    assert any(not torch.equal(before[k], v)
               for k, v in ema.module.state_dict().items() if torch.is_floating_point(v))
    _, result = epoch(ema.module, loader(tmp_path, 'val', cfg), cfg, dev)
    assert result is not None

    skipped = ModelEMA(model, 0.5)
    epoch(model, loader(tmp_path, 'train', cfg, True), cfg, dev,
          optimizer, SkipScaler(), ema=skipped)
    assert skipped.updates == 0


def _cfg(**overrides):
    cfg = yaml.safe_load(Path('configs/base.yaml').read_text())
    cfg.update(size=96, batch=2, workers=0, device='cpu', amp=False,
               pretrained=False, epochs=3, patience=10, scheduler='cosine',
               warmup_epochs=1, ema_decay=0.999)
    cfg.update(overrides)
    return cfg


def _fake_epoch(monkeypatch, fail_after=None):
    info = dict(train_calls=0, val_ids=[], train_id=None, ema=None, raw=None)

    def fake(model, batches, cfg, dev, optimizer=None, scaler=None, threshold=.35, ema=None):
        if optimizer is not None:
            info['train_calls'] += 1
            if fail_after is not None and info['train_calls'] > fail_after:
                raise RuntimeError('simulated interruption')
            info['train_id'] = id(model)
            before = float(next(model.parameters()).detach().abs().mean())
            optimizer.zero_grad(set_to_none=True)
            for p in model.parameters():
                p.grad = torch.full_like(p, 0.01)
            optimizer.step()
            if ema is not None:
                ema.update(model)
                info['ema'] = {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
            info['raw'] = next(model.parameters()).detach().clone()
            value = before + 0.1
            return dict(loss=value, obj=value, box=2 * value, cls=value, missed_gt=0.0), None
        info['val_ids'].append(id(model))
        value = float(next(model.parameters()).detach().abs().mean())
        return (dict(loss=value, obj=value, box=value, cls=value, missed_gt=0.5),
                (dict(map=value, ap50=value), None, None))

    monkeypatch.setattr(train_module, 'epoch', fake)
    monkeypatch.setattr(train_module, 'loader', lambda *a, **k: 'batches')
    monkeypatch.setattr(train_module, 'history_plots', lambda *a, **k: None)
    return info


def _run(monkeypatch, tmp_path, cfg, name, resume=None, fail_after=None):
    info = _fake_epoch(monkeypatch, fail_after)
    out = tmp_path / name
    error = None
    try:
        train_module.train(cfg, tmp_path / 'data', out, resume)
    except RuntimeError as e:
        if str(e) != 'simulated interruption':
            raise
        error = e
    return out, info, error


def _assert_equal(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_equal(a, b)
    else:
        assert left == right


def test_resume_exact_with_ema_and_cosine(tmp_path, monkeypatch):
    cfg = _cfg(epochs=3)
    full, info, error = _run(monkeypatch, tmp_path, cfg, 'full')
    assert error is None
    full_state = torch.load(full / 'last.pt', map_location='cpu', weights_only=True)
    assert full_state['epoch'] == 3 and full_state['ema_updates'] == 3
    first = next(iter(full_state['model']))
    torch.testing.assert_close(full_state['model'][first], info['ema'][first])
    torch.testing.assert_close(full_state['raw_model'][first], info['raw'])
    assert not torch.equal(full_state['model'][first], full_state['raw_model'][first])
    assert len(set(info['val_ids'])) == 1 and info['train_id'] not in info['val_ids']

    part, _, error = _run(monkeypatch, tmp_path, cfg, 'part', fail_after=1)
    assert error is not None
    part_state = torch.load(part / 'last.pt', map_location='cpu', weights_only=True)
    assert part_state['epoch'] == 1 and part_state['ema_updates'] == 1
    resumed, _, error = _run(monkeypatch, tmp_path, cfg, 'part',
                             resume=part / 'last.pt')
    assert error is None
    resumed_state = torch.load(resumed / 'last.pt', map_location='cpu', weights_only=True)
    _assert_equal(full_state, resumed_state)


def test_resume_configuration_compatibility(tmp_path, monkeypatch):
    cfg = _cfg(epochs=2)
    out, _, error = _run(monkeypatch, tmp_path, cfg, 'source')
    assert error is None
    for overrides, name in [
        (dict(epochs=3), 'epochs'),
        (dict(scheduler='step', warmup_epochs=0), 'scheduler'),
        (dict(warmup_epochs=0), 'warmup_epochs'),
        (dict(ema_decay=0.5), 'ema_decay'),
        (dict(lr=cfg['lr'] * 2), 'lr'),
    ]:
        with pytest.raises(ValueError, match='Resume configuration mismatch: ' + name):
            _run(monkeypatch, tmp_path, cfg | overrides, 'bad_' + name,
                 resume=out / 'last.pt')


def test_old_checkpoint_resume(tmp_path, monkeypatch):
    cfg = _cfg(epochs=1, scheduler='step', warmup_epochs=0, ema_decay=0.0)
    out, _, error = _run(monkeypatch, tmp_path, cfg, 'step')
    assert error is None
    state = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
    old = {k: v for k, v in state.items() if k not in ('raw_model', 'ema_updates')}
    old['config'] = {k: v for k, v in old['config'].items()
                     if k not in ('scheduler', 'warmup_epochs', 'ema_decay')}
    old_path = tmp_path / 'old.pt'
    torch.save(old, old_path)
    _, loaded = load(old_path, 'cpu')
    assert loaded['epoch'] == 1 and 'raw_model' not in loaded

    resumed, _, error = _run(monkeypatch, tmp_path, cfg | dict(epochs=2),
                             'old_resume', resume=old_path)
    assert error is None
    resumed_state = torch.load(resumed / 'last.pt', map_location='cpu', weights_only=True)
    assert resumed_state['epoch'] == 2 and resumed_state['ema_updates'] == 0
    assert resumed_state['raw_model'].keys() == resumed_state['model'].keys()
    for key in resumed_state['model']:
        assert torch.equal(resumed_state['model'][key], resumed_state['raw_model'][key])

    with pytest.raises(ValueError, match='Resume configuration mismatch: ema_decay'):
        _run(monkeypatch, tmp_path, cfg | dict(epochs=1, ema_decay=0.999),
             'old_bad', resume=old_path)
