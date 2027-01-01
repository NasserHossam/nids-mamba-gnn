"""All charts and diagrams (PNG, 300 dpi)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

from common import (CLASSES, COUNTS, FIG, FOUR, MODELS, NAME, S, history, mean, per_class, runs, tuning)

BLUE, AQUA, YELLOW, GREY, INK, MUTED = "#2a78d6", "#1baf7a", "#eda100", "#8a8a85", "#1a1a19", "#6b6b66"
ARM = {"none": ("none", BLUE, "o"), "weights": ("class weights", AQUA, "s"), "gan": ("GAN", YELLOW, "^")}
SHORT = {**NAME, "mlp": "MLP", "mlp_deep": "Deeper MLP", "gnn": "GNN", "vmamba": "Vision Mamba"}
FLOW = ["mlp", "mlp_deep"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlesize": 9.5})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#e6e5df", lw=0.7)
    ax.set_axisbelow(True)


def fig_summary():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.35, 1, 1.1], "wspace": 0.12})
    y = np.arange(len(MODELS))[::-1]
    for i, m in zip(y, MODELS):
        for col, filled, off in (("test_macro_f1", True, 0.13), ("unseen_macro_f1", False, -0.13)):
            v = runs(m)[col]
            c = GREY if m in FLOW else BLUE
            ax[0].plot([v.min(), v.max()], [i + off] * 2, color=c, lw=1)
            ax[0].plot(v.mean(), i + off, "o", ms=5.5, color=c, mfc=c if filled else "white")
    ax[0].set_yticks(y, [SHORT[m] for m in MODELS])
    ax[0].set_title("(a) Macro-F1: all vs unseen flows")
    ax[0].set_xlim(0.62, 0.93)
    ax[0].plot([], [], "o", color=INK, label="all test flows")
    ax[0].plot([], [], "o", color=INK, mfc="white", label="unseen only")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2, fontsize=8)
    grid(ax[0])
    for i, m in zip(y, MODELS):
        v = 100 * mean(m, "benign_fpr")
        ax[1].barh(i, v, height=0.55, color=GREY if m in FLOW else BLUE)
        ax[1].text(v + 0.05, i, f"{v:.1f}%", va="center", fontsize=8)
    ax[1].set_yticks(y, [])
    ax[1].set_xlim(0, 3.1)
    ax[1].set_title("(b) Benign false alarms")
    grid(ax[1])
    for i, m in zip(y, MODELS):
        if m == "mlp_deep":
            r, t = 0.8621, mean("mlp_deep_sgd", split="time")
            r = mean("mlp_deep_sgd")            # the time run of this model used the same SGD setup
        else:
            r, t = mean(m), mean(m, split="time")
        ax[2].plot([t, r], [i, i], color="#c3c2b7", lw=1.5, zorder=1)
        ax[2].plot(r, i, "o", color=GREY if m in FLOW else BLUE, ms=5.5)
        ax[2].plot(t, i, "D", color=GREY if m in FLOW else BLUE, mfc="white", ms=5)
        ax[2].text(t - 0.015, i, f"{t:.2f}", va="center", ha="right", fontsize=7.5, color=MUTED)
    ax[2].set_yticks(y, [])
    ax[2].set_xlim(0.3, 0.95)
    ax[2].set_title("(c) Random vs later traffic")
    ax[2].plot([], [], "o", color=INK, label="random split")
    ax[2].plot([], [], "D", color=INK, mfc="white", label="time split")
    ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    grid(ax[2])
    for a in ax:
        a.set_ylim(-0.6, len(MODELS) - 0.4)
        a.tick_params(axis="y", length=0)
    save(fig, "fig_summary")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, text="", fill="#eef4fc", edge=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=1))
        if text:
            ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=8.5, weight="bold")
            ax.text(x + w / 2, y + (h - 4.4) / 2, text, ha="center", va="center", fontsize=7.5, linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.5)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9))

    box(1, 39, 22, 15, "NF-ToN-IoT-v2", "16.9M NetFlow records\n10 classes\n29,245 endpoints", "#f4f4f1", GREY)
    box(27, 39, 22, 15, "Preparation", "28 features, log1p\nscaler fit on train\nclip to ±5", "#f4f4f1", GREY)
    box(53, 39, 22, 15, "Slice split", "slices of 5,000 flows\n70 / 15 / 15\nrandom or time order", "#f4f4f1", GREY)
    box(79, 39, 20, 15, "Balancing", "none\nclass weights\nconditional WGAN-GP", "#f4f4f1", GREY)
    for x in (23.5, 49.5, 75.5):
        arrow((x, 46.5), (x + 3.2, 46.5))
    box(1, 19, 28, 13, "Flow view", "MLP, deeper MLP\none flow at a time")
    box(35, 19, 30, 13, "Window view", "TCN, Transformer, Mamba,\nVision Mamba\n16 flows of one source host")
    box(71, 19, 28, 13, "Graph view", "E-GraphSAGE\nhosts = nodes, flows = edges")
    for x in (15, 50, 85):
        arrow((89, 38.3), (x, 32.8))
    box(14, 1, 34, 12, "Training", "7 optimizers x 2 schedules, chosen on\nvalidation; checkpoint every epoch", "#f4f4f1", GREY)
    box(54, 1, 34, 12, "Evaluation", "macro-F1, unseen-flow macro-F1,\nfalse alarms, per class, later traffic", "#f4f4f1", GREY)
    for x in (15, 50, 85):
        arrow((x, 18.3), (31, 13.8))
    arrow((48.6, 7), (53.2, 7))
    save(fig, "fig_pipeline")


def fig_classes():
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    order = sorted(CLASSES, key=COUNTS.get, reverse=True)
    y = np.arange(len(order))[::-1]
    ax.barh(y, [COUNTS[c] for c in order], height=0.6, color=BLUE)
    for i, c in zip(y, order):
        ax.text(COUNTS[c] * 1.25, i, f"{COUNTS[c]:,}", va="center", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 1e8)
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("flows (log scale)")
    grid(ax)
    save(fig, "fig_classes")


def fig_heatmap():
    order = ["mlp", "mlp_deep", "gnn", "tcn", "transformer", "mamba", "vmamba"]
    cols = sorted(CLASSES, key=COUNTS.get, reverse=True)
    data = np.array([per_class(m)[cols].to_numpy() for m in order])
    cmap = LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#9cc2ee", BLUE, "#123f75"])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.imshow(data, cmap=cmap, vmin=0.25, vmax=1, aspect="auto")
    for i in range(len(order)):
        for j in range(len(cols)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if data[i, j] > 0.72 else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(order)), [SHORT[m] for m in order])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig_heatmap")


def fig_arms():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, gridspec_kw={"wspace": 0.08})
    models = ["mlp", "mlp_deep_sgd", "gnn", "tcn", "transformer", "mamba", "vmamba"]
    y = np.arange(len(models))[::-1]
    for a, col, title in ((ax[0], "test_macro_f1", "(a) All test flows"),
                          (ax[1], "unseen_macro_f1", "(b) Unseen flows only")):
        for i, m in zip(y, models):
            for arm, off in (("none", 0.2), ("weights", 0.0), ("gan", -0.2)):
                v = runs(m, "random", arm)[col]
                label, c, mk = ARM[arm]
                if len(v) > 1:
                    a.plot([v.min(), v.max()], [i + off] * 2, color=c, lw=1.2)
                a.plot(v.mean(), i + off, mk, color=c, mfc=c if len(v) > 1 else "white", ms=5.5, mew=1.3)
        a.set_title(title)
        grid(a)
    ax[0].set_yticks(y, ["Deeper MLP (SGD)" if m == "mlp_deep_sgd" else SHORT[m] for m in models])
    ax[0].tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], color=c, marker=mk, ls="", label=l) for l, c, mk in ARM.values()]
    handles.append(plt.Line2D([], [], color=MUTED, marker="o", mfc="white", ls="", label="hollow = one run"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.07), fontsize=8)
    save(fig, "fig_balancing")


def fig_curves():
    models = ["mlp", "gnn", "tcn", "transformer", "mamba", "vmamba"]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.5), sharex=False, sharey=True,
                           gridspec_kw={"wspace": 0.08, "hspace": 0.55})
    for a, m in zip(ax.flat, models):
        for arm in ("none", "weights"):
            h = history(m, arm)
            label, c, _ = ARM[arm]
            a.plot([e["epoch"] + 1 for e in h], [e["val_macro_f1"] for e in h], color=c, lw=1.4, label=label)
        a.set_title(SHORT[m])
        grid(a, "y")
    ax[1, 1].set_xlabel("epoch")
    ax[0, 0].set_ylabel("validation macro-F1")
    ax[1, 0].set_ylabel("validation macro-F1")
    ax[0, 0].set_ylim(0.5, 0.92)
    ax[0, 0].legend(loc="lower right", fontsize=8)
    save(fig, "fig_curves")


def fig_tuning():
    models = ["mlp", "mlp_deep", "gnn", "tcn", "transformer", "mamba", "vmamba"]
    opts = ["adamw", "adam", "nadam", "radam", "rmsprop", "sgd", "lion"]
    cols = [(o, s) for o in opts for s in ("none", "cosine")]
    data = np.zeros((len(models), len(cols)))
    for i, m in enumerate(models):
        t = tuning(m).set_index(["optimizer", "scheduler"]).val_macro_f1
        data[i] = 100 * (t.loc[cols].to_numpy() - t.loc[("adamw", "none")])
    cmap = LinearSegmentedColormap.from_list("d", ["#b5443c", "#f0efec", BLUE])
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.imshow(data, cmap=cmap, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect="auto")
    for i in range(len(models)):
        best = data[i].argmax()
        for j in range(len(cols)):
            ax.text(j, i, f"{data[i, j]:+.1f}", ha="center", va="center", fontsize=6.8,
                    weight="bold" if j == best else "normal",
                    color="white" if abs(data[i, j]) > 1.8 else INK)
    ax.set_xticks(range(len(cols)), [f"{o}\n{'cos' if s == 'cosine' else 'const'}" for o, s in cols], fontsize=7)
    ax.set_yticks(range(len(models)), [SHORT[m] for m in models])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig_tuning")


def fig_cost():
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m in MODELS:
        d = runs(m)
        x, y = d.train_minutes.mean(), d.unseen_macro_f1.mean()
        ax.plot(x, y, "o", ms=7, color=GREY if m in FLOW else BLUE)
        dx, dy, ha = {"mlp": (1.12, 0.002, "left"), "mlp_deep": (1.0, -0.008, "center"),
                      "gnn": (1.0, -0.008, "center"), "tcn": (1.0, 0.005, "center"),
                      "transformer": (1.12, 0.002, "left"), "mamba": (1.0, -0.008, "center"),
                      "vmamba": (0.85, 0.0, "right")}[m]
        ax.text(x * dx, y + dy, SHORT[m], fontsize=7.5, ha=ha, va="center")
    ax.set_xscale("log")
    ax.set_xlim(5, 400)
    ax.set_ylim(0.645, 0.775)
    ax.set_xlabel("training minutes per run on one T4 (log scale)")
    ax.set_ylabel("macro-F1 on unseen flows")
    grid(ax, "both")
    save(fig, "fig_cost")


if __name__ == "__main__":
    for f in (fig_summary, fig_pipeline, fig_classes, fig_heatmap, fig_arms, fig_curves, fig_tuning, fig_cost):
        f()
