"""Training utilities: learning-rate schedules and model EMA."""
import copy
import math

import torch

SCHEDULES = ('step', 'cosine')
DEFAULTS = dict(scheduler='step', warmup_epochs=0, ema_decay=0.0)
WARMUP_START = 0.1
COSINE_MIN = 0.01
EMA_RAMP = 10.0


def validate_training_config(cfg):
    """Validate schedule and EMA settings, returning normalized values."""
    epochs = cfg.get('epochs')
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    scheduler = cfg.get('scheduler', DEFAULTS['scheduler'])
    if scheduler not in SCHEDULES:
        raise ValueError("scheduler must be 'step' or 'cosine'")
    warmup = cfg.get('warmup_epochs', DEFAULTS['warmup_epochs'])
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError('warmup_epochs must be a non-negative integer')
    if scheduler == 'cosine' and warmup >= epochs:
        raise ValueError('warmup_epochs must be less than epochs')
    decay = cfg.get('ema_decay', DEFAULTS['ema_decay'])
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not (0 <= decay < 1):
        raise ValueError('ema_decay must be in [0, 1)')
    return scheduler, warmup, float(decay)


def schedule_factor(epoch, epochs, warmup_epochs=0):
    """Multiplier for a 0-based epoch: linear warmup 0.1 -> 1, then cosine -> 0.01."""
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return WARMUP_START + (1.0 - WARMUP_START) * epoch / warmup_epochs
    span = epochs - 1 - warmup_epochs
    if span <= 0 or epoch <= warmup_epochs:
        return 1.0
    progress = min(1.0, (epoch - warmup_epochs) / span)
    return COSINE_MIN + (1.0 - COSINE_MIN) * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_scheduler(optimizer, cfg):
    """Create the unchanged StepLR for step mode or an epoch LambdaLR for cosine."""
    scheduler, warmup, _ = validate_training_config(cfg)
    if scheduler == 'step':
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=.5)
    epochs = cfg['epochs']
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch: schedule_factor(epoch, epochs, warmup))


def ema_decay_at(decay, updates):
    """Effective EMA decay after ``updates`` optimizer steps."""
    return min(float(decay), (1.0 + updates) / (EMA_RAMP + updates))


class ModelEMA:
    """Frozen deep copy of the model, updated after successful optimizer steps."""

    def __init__(self, model, decay):
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not (0 < decay < 1):
            raise ValueError('ema_decay must be in (0, 1) to enable EMA')
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = ema_decay_at(self.decay, self.updates)
        target = self.module.state_dict()
        for key, value in model.state_dict().items():
            ema = target[key]
            if torch.is_floating_point(value):
                ema.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                ema.copy_(value)


EMA = ModelEMA
