import pytest, torch
from src.models_sup import DeepMLP
from src.optim import OPTIMIZERS, SCHEDULERS, Lion, make_optimizer, make_scheduler
from src.supervised import F_DIM, N_CLASSES, evaluate, train_model


def data(n=1024):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, F_DIM, generator=g)
    y = (x @ torch.randn(F_DIM, N_CLASSES, generator=g)).argmax(1)
    return x, y


def fit(**kw):
    torch.manual_seed(0)
    x, y = data()
    model = DeepMLP(F_DIM, N_CLASSES, hidden=(64, 64, 32), dropout=0.0)

    def batches(ep):
        for i in range(0, len(x), 128):
            yield (x[i:i + 128],), y[i:i + 128]

    def val(m):
        m.eval()
        with torch.no_grad():
            return evaluate(y.numpy(), m(x).argmax(1).numpy())["macro_f1"]
    hist = train_model(model, batches, val, 40, steps_per_epoch=8, log=lambda s: None, **kw)
    return model, val, hist


@pytest.mark.parametrize("opt", OPTIMIZERS)
@pytest.mark.parametrize("sched", SCHEDULERS)
def test_every_setup_learns(opt, sched):
    _, _, hist = fit(optimizer=opt, scheduler=sched)
    assert hist[-1]["loss"] < 0.75 * hist[0]["loss"]


def test_ema_keeps_the_validated_weights():
    model, val, hist = fit(ema=0.99, label_smoothing=0.05)
    assert val(model) == pytest.approx(max(h["val_macro_f1"] for h in hist))


def test_cosine_warms_up_then_decays():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = make_optimizer("sgd", [p], lr=1.0)
    s = make_scheduler("cosine", opt, 100)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); s.step()
    assert lrs[0] < lrs[4] == pytest.approx(1.0) and lrs[-1] < 0.02


def test_lion_step_is_lr_times_sign():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    p.grad = torch.tensor([5.0, -0.01])
    Lion([p], lr=0.1).step()
    assert torch.allclose(p.data, torch.tensor([0.9, -0.9]))


def test_deep_mlp_depth():
    m = DeepMLP(F_DIM, N_CLASSES)
    assert sum(isinstance(l, torch.nn.Linear) for l in m.net) == 5      # 4 hidden + output
