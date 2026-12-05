"""Figures for the dataset, cross-validation, and final holdout evaluation."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import auc, roc_curve

from data import BIOMARKERS, FEATURES, NUMERIC, TARGET


PURPLE = "#5a37a7"
MUTED = "#a99acb"
DARK = "#242039"
PALETTE = LinearSegmentedColormap.from_list("plum", ["#f7f3fd", "#aa8cda", "#472483"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": DARK,
                     "text.color": DARK, "xtick.color": DARK, "ytick.color": DARK})


def save(fig, output, *aliases):
    for path in (output, *aliases):
        fig.savefig(path, dpi=225, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def tidy(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#beb7ca")
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color="#e7e1ee", linewidth=0.7)


def plot_eda(train, output):
    counts = train[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.8, 3.0), layout="constrained")
    bars = ax.bar(counts.index, counts.values, width=0.56, color=PURPLE)
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=3)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set(xlabel="Recorded VA group", ylabel="Training observations")
    tidy(ax)
    save(fig, output / "class_distribution.png", output / "training_class_distribution.png")

    missing = (train[FEATURES].isna().mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.25), layout="constrained")
    bars = ax.barh(missing.index, missing.values, color=PURPLE, height=0.62)
    ax.bar_label(bars, labels=[f"{value:.1f}%" for value in missing], padding=3, fontsize=8)
    ax.set(xlabel="Missing training observations (%)", xlim=(0, max(1.0, missing.max() * 1.20)))
    tidy(ax, "x")
    save(fig, output / "missing_values.png", output / "training_missingness.png")

    selected = ["DaysSinceBaseline", "IRF", "SRF", "SHRM"]
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.6), layout="constrained")
    for ax, name in zip(axes.flat, selected):
        values = train[name].dropna()
        if name in BIOMARKERS:
            values = np.log10(1 + values)
            xlabel = "log₁₀(1 + voxel count)"
            title = BIOMARKERS[name][1]
        else:
            xlabel = "Days since baseline"
            title = "Days since baseline"
        ax.hist(values, bins=32, color=PURPLE, edgecolor="white", linewidth=0.35)
        ax.set(title=title, xlabel=xlabel, ylabel="Training observations")
        tidy(ax)
    save(fig, output / "histograms.png")

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.3), layout="constrained", sharey=True)
    for ax, name in zip(axes, ["IRF", "SRF", "SHRM"]):
        samples = [np.log10(1 + train.loc[train[TARGET].eq(label), name].dropna()) for label in counts.index]
        boxes = ax.boxplot(samples, patch_artist=True, showfliers=False,
                           medianprops={"color": DARK, "linewidth": 1.3})
        for box in boxes["boxes"]:
            box.set(facecolor="#ddd0f5", edgecolor=PURPLE)
        ax.set_xticks(range(1, len(counts) + 1), counts.index, rotation=15)
        ax.set(title=BIOMARKERS[name][1], xlabel="VA group")
        tidy(ax)
    axes[0].set_ylabel("log₁₀(1 + voxel count)")
    save(fig, output / "boxplots.png", output / "training_biomarker_distributions.png")

    labels = sorted(train[TARGET].astype(str).unique())
    target_rank = train[TARGET].astype(str).map(
        {label: rank for rank, label in enumerate(labels)}
    )
    correlations = train[NUMERIC].copy()
    correlations["VA group (ordinal)"] = target_rank
    corr = correlations.corr(method="spearman")
    short = ["Days", *(value[1] for value in BIOMARKERS.values())]
    short.append("VA rank")
    fig, ax = plt.subplots(figsize=(6.3, 5.3), layout="constrained")
    heat = ax.imshow(corr, cmap="PuOr", vmin=-1, vmax=1)
    ax.set_xticks(range(len(short)), short, rotation=40, ha="right")
    ax.set_yticks(range(len(short)), short)
    ax.set_title("Spearman correlation (VA groups ranked ordinally)")
    for (i, j), score in np.ndenumerate(corr.to_numpy()):
        if np.isfinite(score):
            ax.text(j, i, f"{score:.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if abs(score) > 0.66 else DARK)
    fig.colorbar(heat, ax=ax, shrink=0.82, label="Spearman ρ")
    save(fig, output / "correlation_heatmap.png", output / "training_spearman.png")
    corr.to_csv(output / "training_spearman.csv")
    corr.to_csv(output / "correlation_heatmap.csv")


def plot_cv(comparison, output):
    names = [row["model"].replace("Histogram gradient boosting", "Hist. gradient boosting")
             for row in comparison]
    scores = [row["macro_f1"] for row in comparison]
    errors = [row["macro_f1_sd"] for row in comparison]
    fig, ax = plt.subplots(figsize=(6.0, 2.75), layout="constrained")
    bars = ax.barh(names, scores, color=[PURPLE, *([MUTED] * (len(names) - 1))], height=0.52)
    ax.errorbar(scores, names, xerr=errors, fmt="none", color=DARK, capsize=3)
    for bar, score, error in zip(bars, scores, errors):
        ax.text(score + error + 0.012, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", ha="left", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Grouped validation macro-F1 (mean ± SD)",
           xlim=(0, max(0.6, max(scores) + max(errors) + 0.10)))
    tidy(ax, "x")
    save(fig, output / "grouped_cv_comparison.png")


def plot_confusion(cm, labels, output):
    percentages = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.7, 3.65), layout="constrained")
    heat = ax.imshow(percentages, cmap=PALETTE, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=12)
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted VA group", ylabel="Recorded VA group")
    for (i, j), count in np.ndenumerate(cm):
        fraction = percentages[i, j]
        ax.text(j, i, f"{count:,}\n{fraction:.0%}", ha="center", va="center",
                color="white" if fraction > 0.65 else DARK, fontsize=9.5)
    fig.colorbar(heat, ax=ax, shrink=0.81, label="Share of actual group")
    save(fig, output / "holdout_confusion_matrix.png")


def plot_per_class(rows, output):
    fig, ax = plt.subplots(figsize=(5.9, 3.2), layout="constrained")
    locations = np.arange(len(rows))
    for index, (metric, colour) in enumerate(zip(["precision", "recall", "f1-score"],
                                                 ["#9e81c9", "#234e6b", PURPLE])):
        offset = (index - 1) * 0.24
        ax.bar(locations + offset, [row[metric] for row in rows], width=0.22,
               color=colour, label=metric.replace("f1-score", "F1").capitalize())
    ax.set_xticks(locations, [row["class"] for row in rows])
    ax.set(xlabel="Recorded VA group", ylabel="Score", ylim=(0, 1.0))
    ax.legend(frameon=False, ncols=3, loc="upper center")
    tidy(ax)
    save(fig, output / "holdout_per_class.png")


def plot_roc(y_true, probabilities, labels, output):
    fig, ax = plt.subplots(figsize=(5.8, 4.2), layout="constrained")
    for index, label in enumerate(labels):
        false_positive, true_positive, _ = roc_curve(
            np.asarray(y_true) == label, probabilities[:, index]
        )
        area = auc(false_positive, true_positive)
        ax.plot(false_positive, true_positive, linewidth=1.6,
                label=f"{label} (AUC {area:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=MUTED, label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    save(fig, output / "holdout_roc.png")
