"""The additional charts and diagrams of the long version of the paper."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from common import CLASSES, COUNTS, MODELS, S, SPLIT, history, mean, runs
from extra import cls, support
from figures import AQUA, BLUE, FLOW, GREY, INK, MUTED, SHORT, YELLOW, grid, save

BY_SIZE = sorted(CLASSES, key=COUNTS.get, reverse=True)
SEQ = LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#9cc2ee", BLUE, "#123f75"])
DIV = LinearSegmentedColormap.from_list("d", ["#b5443c", "#f0efec", BLUE])
TIME_MODELS = ["mlp", "mlp_deep_sgd", "gnn", "tcn", "transformer", "mamba", "vmamba"]


def label(m):
    return "Deeper MLP (SGD)" if m == "mlp_deep_sgd" else SHORT[m]


def heat(name, data, models, cmap=SEQ, vmin=0, vmax=1, norm=None, fmt="{:.2f}", cols=BY_SIZE):
    fig, ax = plt.subplots(figsize=(7.2, 0.33 * len(models) + 0.5))
    kw = {"norm": norm} if norm else {"vmin": vmin, "vmax": vmax}
    ax.imshow(data, cmap=cmap, aspect="auto", **kw)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            dark = abs(v) > 0.1 if norm else v > vmin + 0.7 * (vmax - vmin)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(models)), [label(m) for m in models])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, name)


def fig_views():
    """How the same flows are arranged for the three kinds of model."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"wspace": 0.08})
    for a, t in zip(ax, ("(a) Flow view", "(b) Window view", "(c) Graph view")):
        a.set_xlim(0, 10)
        a.set_ylim(0, 8)
        a.axis("off")
        a.set_title(t)
    host = [BLUE, AQUA, BLUE, YELLOW, BLUE, AQUA]
    for i, c in enumerate(host):
        y = 6.6 - i * 1.1
        ax[0].add_patch(Rectangle((1, y), 3, 0.7, color=c))
        ax[0].annotate("", xy=(6.3, y + 0.35), xytext=(4.3, y + 0.35),
                       arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
        ax[0].text(6.6, y + 0.35, "class", va="center", fontsize=8)
    for r, (c, n) in enumerate(((BLUE, 3), (AQUA, 2), (YELLOW, 1))):
        y = 5.8 - r * 1.9
        for j in range(5):
            ax[1].add_patch(Rectangle((1 + j * 1.45, y), 1.2, 0.8, facecolor=c if j < n else "white",
                                      edgecolor=c, lw=1, ls="-" if j < n else ":"))
        ax[1].text(1, y + 1.1, f"host {r + 1}", fontsize=7.5, color=MUTED)
    ax[1].text(5, 0.5, "dotted = padding; 16 slots in the study", ha="center", fontsize=7.5, color=MUTED)
    pos = {"A": (2, 6), "B": (8, 6.3), "C": (5, 3.6), "D": (2.2, 1.2), "E": (8, 1.4)}
    for u, v, c in (("A", "C", BLUE), ("A", "B", BLUE), ("D", "C", AQUA), ("E", "C", YELLOW), ("B", "C", BLUE),
                    ("A", "D", AQUA)):
        ax[2].annotate("", xy=pos[v], xytext=pos[u],
                       arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, shrinkA=9, shrinkB=9))
    for k, p in pos.items():
        ax[2].add_patch(Circle(p, 0.55, fc="#f4f4f1", ec=GREY, lw=1))
        ax[2].text(*p, k, ha="center", va="center", fontsize=8)
    save(fig, "fig_views")


def fig_blocks():
    """The inside of each model."""
    rows = [("MLP", ["28 features", "Linear 128\nReLU, dropout", "Linear 128\nReLU", "Linear 10"]),
            ("Deeper MLP", ["28 features", "4 x (Linear, LayerNorm,\nGELU, dropout)\n256-256-128-64", "Linear 10"]),
            ("TCN", ["16 x 30", "1x1 conv\n64 channels", "3 residual blocks\ndilation 1, 2, 4", "1x1 conv\n10"]),
            ("Transformer", ["16 x 30", "Linear 64 +\nposition", "2 encoder layers\n4 heads, FF 256", "LayerNorm,\nLinear 10"]),
            ("Mamba", ["16 x 30", "Linear 64", "2 x bidirectional\nMamba, state 16", "RMSNorm,\nLinear 10"]),
            ("Vision Mamba", ["16 x 28 image", "32 patches\nrow + column\nembedding", "row scan, then\ncolumn scan", "mean per row,\nLinear 10"]),
            ("E-GraphSAGE", ["edges: 28\nnodes: ones", "2 x (edge message,\nmean, node update)", "[source, target,\nflow]", "Linear 64, ReLU,\nLinear 10"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    for i, (name, steps) in enumerate(rows):
        y = 61 - i * 9.9
        flow = name.endswith("MLP")
        ax.text(14.5, y + 3.8, name, ha="right", va="center", weight="bold", fontsize=8.5)
        w = (84 - 3 * (len(steps) - 1)) / len(steps)
        for j, t in enumerate(steps):
            x = 16 + j * (w + 3)
            ax.add_patch(FancyBboxPatch((x, y), w, 7.6, boxstyle="round,pad=0.2,rounding_size=0.8",
                                        fc="#f4f4f1" if flow else "#eef4fc", ec=GREY if flow else BLUE, lw=0.8))
            ax.text(x + w / 2, y + 3.8, t, ha="center", va="center", fontsize=7, linespacing=1.15)
            if j:
                ax.annotate("", xy=(x - 0.2, y + 3.8), xytext=(x - 2.8, y + 3.8),
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8))
    save(fig, "fig_blocks")


def fig_drop():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(TIME_MODELS))
    for off, lab, c, vals in ((-0.27, "random split, all test flows", BLUE, [mean(m) for m in TIME_MODELS]),
                              (0.0, "random split, unseen flows", AQUA,
                               [mean(m, "unseen_macro_f1") for m in TIME_MODELS]),
                              (0.27, "time split", YELLOW, [mean(m, split="time") for m in TIME_MODELS])):
        ax.bar(x + off, vals, width=0.25, color=c, label=lab)
        for i, v in enumerate(vals):
            ax.text(i + off, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.8)
    ax.set_xticks(x, [label(m) for m in TIME_MODELS], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8)
    ax.tick_params(axis="x", length=0)
    grid(ax, "y")
    save(fig, "fig_drop")


def fig_class_heatmaps():
    heat("fig_unseen_heat", np.array([cls(m, part="test_unseen")[BY_SIZE] for m in MODELS]), MODELS)
    heat("fig_time_heat", np.array([cls(m, split="time")[BY_SIZE] for m in TIME_MODELS]), TIME_MODELS)
    four = ["mlp", "gnn", "tcn", "transformer", "mamba", "vmamba"]
    delta = np.array([(cls(m, arm="weights") - cls(m))[BY_SIZE] for m in four])
    heat("fig_weights_delta", delta, four, cmap=DIV, norm=TwoSlopeNorm(0, -0.2, 0.2), fmt="{:+.2f}")


def fig_rare():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    marks = dict(zip(MODELS, ["o", "s", "D", "^", "v", "P", "*"]))
    cols = dict(zip(MODELS, [GREY, INK, "#b5443c", YELLOW, AQUA, "#7a4fbf", BLUE]))
    for a, c in zip(ax, ("mitm", "ransomware")):
        for m in MODELS:
            a.plot(cls(m, "recall")[c], cls(m, "precision")[c], marks[m], color=cols[m], ms=8, label=SHORT[m])
        for f in (0.3, 0.5, 0.7, 0.8):
            r = np.linspace(f / (2 - f) + 0.005, 1, 100)
            a.plot(r, f * r / (2 * r - f), color="#d5d4ce", lw=0.7, zorder=0)
            a.text(1.0, f / (2 - f), f"F1 {f}", fontsize=6.5, color=MUTED, ha="right", va="bottom")
        a.set_title(f"{c} ({support()[c]:,} test flows)")
        a.set_xlim(0, 1.02)
        a.set_ylim(0, 1.02)
        a.set_xlabel("recall")
    ax[0].set_ylabel("precision")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.09),
               fontsize=7.5, handletextpad=0.2, columnspacing=0.8)
    save(fig, "fig_rare")


def fig_time_mix():
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    train = [4587889, 2950604, 181743, 190293, 1249876, 388945, 2294433, 3998, 9745, 2474]
    test = [707287, 464695, 790464, 88757, 231326, 213652, 36228, 2551, 4346, 694]
    y = np.arange(len(BY_SIZE))[::-1]
    for vals, off, lab, c in ((train, 0.19, "training", BLUE), (test, -0.19, "test (latest)", YELLOW)):
        share = [100 * vals[CLASSES.index(k)] / sum(vals) for k in BY_SIZE]
        ax.barh(y + off, share, height=0.36, color=c, label=lab)
        for i, v in zip(y, share):
            ax.text(v + 0.4, i + off, f"{v:.1f}" if v >= 0.1 else f"{v:.2f}", va="center", fontsize=6.3)
    ax.set_yticks(y, BY_SIZE)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 45)
    ax.set_xlabel("share of the split (%)")
    ax.legend(loc="lower right", fontsize=8)
    grid(ax)
    save(fig, "fig_time_mix")


def fig_loss():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"wspace": 0.25})
    for opt, m, lab, c in (("radam", "mlp", "MLP, RAdam", GREY),
                              ("sgd", "mlp_deep", "deeper MLP, SGD", YELLOW),
                              ("radam", "mlp_deep", "deeper MLP, RAdam", BLUE)):
        h = history(m, optimizer=opt)
        e = [r["epoch"] + 1 for r in h]
        ax[0].plot(e, [r["loss"] for r in h], color=c, lw=1.5, label=lab)
        ax[1].plot(e, [r["val_macro_f1"] for r in h], color=c, lw=1.5, label=lab)
    for a, t in zip(ax, ("(a) Training loss", "(b) Validation macro-F1")):
        a.set_title(t)
        a.set_xlabel("epoch")
        grid(a, "y")
    ax[0].legend(fontsize=8)
    save(fig, "fig_loss")


def fig_select():
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    d = S[S.split == "random"]
    for flow, c, lab in ((True, GREY, "flow models"), (False, BLUE, "context models")):
        e = d[d.model.str.startswith("mlp") == flow]
        ax.plot(e.val_macro_f1, e.test_macro_f1, "o", ms=4.5, color=c, label=lab, alpha=0.85)
    ax.plot([0.75, 0.93], [0.75, 0.93], color="#c3c2b7", lw=0.8, zorder=0)
    ax.text(0.905, 0.897, "equal", fontsize=7, color=MUTED, rotation=45)
    ax.set_xlim(0.75, 0.93)
    ax.set_ylim(0.75, 0.93)
    ax.set_xlabel("validation macro-F1")
    ax.set_ylabel("test macro-F1")
    ax.legend(loc="upper left", fontsize=8)
    grid(ax, "both")
    save(fig, "fig_select")


if __name__ == "__main__":
    for f in (fig_views, fig_blocks, fig_drop, fig_class_heatmaps, fig_rare, fig_time_mix, fig_loss, fig_select):
        f()
