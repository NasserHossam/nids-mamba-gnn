"""Optimizers, learning-rate schedules and weight averaging for train_model."""
import math
import torch

# Default learning rate per optimizer. Each needs its own scale: Lion takes
# sign steps (small lr), SGD needs a large one.
DEFAULT_LR = {"adamw": 2e-3, "adam": 2e-3, "nadam": 2e-3, "radam": 2e-3,
              "rmsprop": 1e-3, "sgd": 5e-2, "lion": 3e-4}
OPTIMIZERS = tuple(DEFAULT_LR)
SCHEDULERS = ("none", "cosine", "onecycle")


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al., 2023): sign of an interpolated momentum, decoupled weight decay."""

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("exp_avg", torch.zeros_like(p))
                update = (m * b1 + p.grad * (1 - b1)).sign_()
                p.mul_(1 - g["lr"] * g["weight_decay"]).add_(update, alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


def make_optimizer(name, params, lr=None, weight_decay=1e-4):
    lr = DEFAULT_LR[name] if lr is None else lr
    o = torch.optim
    if name == "adamw":
        return o.AdamW(params, lr, weight_decay=weight_decay)
    if name == "adam":
        return o.Adam(params, lr, weight_decay=weight_decay)
    if name == "nadam":
        return o.NAdam(params, lr, weight_decay=weight_decay, decoupled_weight_decay=True)
    if name == "radam":
        return o.RAdam(params, lr, weight_decay=weight_decay, decoupled_weight_decay=True)
    if name == "rmsprop":
        return o.RMSprop(params, lr, weight_decay=weight_decay, momentum=0.9)
    if name == "sgd":
        return o.SGD(params, lr, weight_decay=weight_decay, momentum=0.9, nesterov=True)
    if name == "lion":
        return Lion(params, lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")


def make_scheduler(name, opt, total_steps, warmup=0.05, floor=0.01):
    """Per-step schedule, or None.
    cosine: linear warmup over the first 5% of steps, then cosine decay to 1% of the lr.
    onecycle: rise to the lr over the first 30% of steps, then anneal to near zero."""
    if name == "none":
        return None
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=max(total_steps, 2),
            cycle_momentum=False)
    if name == "cosine":
        w = max(1, int(warmup * total_steps))

        def factor(step):
            if step < w:
                return (step + 1) / w
            t = min(1.0, (step - w) / max(1, total_steps - w))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
        return torch.optim.lr_scheduler.LambdaLR(opt, factor)
    raise ValueError(f"unknown scheduler {name!r}")


def make_ema(model, decay):
    """Moving average of the weights. Early steps use a smaller decay, so the
    average is not held back by the random initial weights in short runs."""
    def avg(ema_p, p, n):
        d = min(decay, (1 + float(n)) / (10 + float(n)))
        return ema_p * d + p * (1 - d)
    return torch.optim.swa_utils.AveragedModel(model, avg_fn=avg)
