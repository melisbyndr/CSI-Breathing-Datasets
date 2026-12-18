"""Draw the README figures from the saved results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as c
from .features import bandpass, fft, fftfreq, parse_file, subcarrier_scores

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False,
})


def leakage(metrics):
    protocols = [
        ("Random window split (leaky)", "random_split_all_features"),
        ("Features picked on all data", "loro_paper_features_optimistic"),
        ("Held-out recording, all 51", "loro_all_features"),
        ("Held-out recording, nested selection", "loro_nested_selection"),
        ("Always predict majority", "majority_baseline"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for ax, stage, title in zip(axes, ("stage1", "stage2"),
                                ("Stage 1: is someone breathing?", "Stage 2: regular or irregular?")):
        for i, (_, key) in enumerate(protocols):
            m = metrics[stage][key]
            color = ORANGE if key == "random_split_all_features" else (
                BLUE if key == "loro_nested_selection" else "#b9b8b2")
            ax.barh(i, m["macro_f1"], color=color, height=0.55)
            right = m["macro_f1"]
            if "ci95" in m:
                ax.plot(m["ci95"], [i, i], color=INK, linewidth=1.2)
                right = m["ci95"][1]
            ax.text(right + 0.015, i, f"{m['macro_f1']:.2f}", va="center", fontsize=9)
        ax.set_yticks(range(len(protocols)))
        ax.set_yticklabels([p[0] for p in protocols] if stage == "stage1" else [])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Macro-F1 (line: 95% CI over recordings)")
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    fig.tight_layout()
    return fig


def per_recording():
    df = pd.read_csv(c.RESULTS_DIR / "per_recording_accuracy.csv")
    colors = {"regular": BLUE, "irregular": ORANGE, "motion": AQUA, "empty": YELLOW}
    kind = {f: lab for f, lab in c.LABELS.items()}
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2))
    titles = {"stage1": "Stage 1: held-out accuracy", "stage2": "Stage 2: held-out accuracy"}
    for ax, (stage, part) in zip(axes, df.groupby("stage")):
        part = part.assign(kind=part["recording"].map(kind)).sort_values("accuracy")
        y = np.arange(len(part))
        ax.hlines(y, 0, part["accuracy"], color=GRID, linewidth=2)
        ax.scatter(part["accuracy"], y, s=48, c=part["kind"].map(colors),
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(part["recording"].str.replace(".txt", "", regex=False), fontsize=8)
        ax.set_xlim(0, 1.03)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of windows classified correctly")
        ax.set_title(titles[stage])
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=v, label=k) for k, v in colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def bpm_error():
    df = pd.read_csv(c.RESULTS_DIR / "bpm_windows.csv")
    table = df.pivot_table(index="target", columns="window_sec", values="abs_error")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for w, color in zip((15, 30, 60), (ORANGE, BLUE, AQUA)):
        ax.plot(table.index, table[w], color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, label=f"{w} s window")
    ax.set_xticks(table.index)
    ax.set_xlabel("Paced breathing rate (breaths/min)")
    ax.set_ylabel("Mean absolute error (breaths/min)")
    ax.set_ylim(bottom=0)
    ax.set_title("Rate error is largest with 15 s windows")
    ax.legend()
    fig.tight_layout()
    return fig


def signal(data_dir):
    ts, matrix = parse_file(Path(data_dir) / "paced12_120s.txt")
    t = ts - ts[0]
    mask = t < 60
    t, matrix = t[mask], matrix[mask]
    fs = (len(t) - 1) / t[-1]
    top = np.argsort(subcarrier_scores(matrix, fs))[-10:]
    combined = np.mean(matrix[:, top], axis=1)
    filtered = bandpass(combined, fs)
    spec = np.abs(fft(filtered))
    freq = fftfreq(len(filtered), 1 / fs)
    keep = (freq > 0) & (freq <= 0.6)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3), gridspec_kw={"width_ratios": [2, 1]})
    a.plot(t, filtered, color=BLUE, linewidth=2)
    a.set_xlabel("Time (s)")
    a.set_ylabel("Filtered amplitude")
    a.set_title("One minute of CSI while breathing at 12 breaths/min")
    b.plot(freq[keep] * 60, spec[keep], color=BLUE, linewidth=2)
    b.axvline(12, color=MUTED, linestyle="--", linewidth=1)
    b.text(12.6, spec[keep].max() * 0.9, "paced target", fontsize=9, color=MUTED)
    b.set_xlabel("Breaths/min")
    b.set_ylabel("Spectral magnitude")
    b.set_title("Spectrum")
    fig.tight_layout()
    return fig


def run(data_dir):
    c.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(c.RESULTS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    figures = {"leakage.png": leakage(metrics), "per_recording.png": per_recording(),
               "bpm_error.png": bpm_error(), "signal.png": signal(data_dir)}
    for name, fig in figures.items():
        fig.savefig(c.FIGURES_DIR / name, dpi=160)
        plt.close(fig)
    print("Saved figures to", c.FIGURES_DIR)
