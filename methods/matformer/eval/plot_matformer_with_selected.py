"""Plot MatFormer curves against the existing selected-ablation tradeoff figures."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
SELECTED_DIR = Path(
    os.environ.get("SELECTED_ABLATION_SOURCE_ROOT", "${EXPERIMENT_ROOT}/selected_ablation_clean_plots_20260517")
)
DPI = 300
FACE = "#f5f0e3"
GRID = "#c9d0cc"
TEXT = "#2a2422"

STYLE = {
    "StruJEPA": {"color": "#d62728", "marker": "o"},
    "StruJEPA(flatten)": {"color": "#d62728", "marker": "o"},
    "StruJEPA_small": {"color": "#d62728", "marker": "o"},
    "MatFormer": {"color": "#6f4eb6", "marker": "P"},
    "original": {"color": "#555555", "marker": "^"},
    "previous StruJEPA": {"color": "#1f5d78", "marker": "s"},
    "w/o weight completion": {"color": "#bf6500", "marker": "D"},
    "w/o LPE": {"color": "#2f8b4b", "marker": "X"},
}
DRAW_ORDER = [
    "original",
    "previous StruJEPA",
    "w/o weight completion",
    "w/o LPE",
    "StruJEPA",
    "StruJEPA_small",
    "MatFormer",
]
LEGEND_ORDER = [
    "StruJEPA",
    "MatFormer",
    "original",
    "previous StruJEPA",
    "w/o weight completion",
    "w/o LPE",
]
MODEL_LINESTYLE = {"WiFo small": "-", "WiFo base": "--"}
MODEL_ORDER = ["WiFo small", "WiFo base"]
TASK_ORDER = [("temporal", "WiFo Temporal Prediction"), ("fre", "WiFo Frequency Prediction")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-dir", type=Path, default=SELECTED_DIR)
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "assets" / "performance" / "all")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "assets" / "performance" / "generated" / "plots")
    return parser.parse_args()


def configure_axis(ax, title: str, xlabel: str, ylabel: str | None) -> None:
    ax.set_facecolor(FACE)
    ax.grid(True, color=GRID, linewidth=1.25, alpha=0.58)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(TEXT)
        ax.spines[spine].set_linewidth(1.4)
    ax.tick_params(axis="both", colors=TEXT, labelsize=12, width=1.2, length=4)
    ax.set_title(title, fontsize=16, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, fontsize=14, color=TEXT, labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14, color=TEXT, labelpad=12)


def labels_in(df: pd.DataFrame) -> list[str]:
    present = set(df["display_label"].dropna().astype(str))
    return [label for label in DRAW_ORDER if label in present]


def legend_labels_in(df: pd.DataFrame) -> list[str]:
    present = set(df["display_label"].dropna().astype(str))
    return [label for label in LEGEND_ORDER if label in present]


def normalize_wifo_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["display_label"] = out["display_label"].replace({"StruJEPA(flatten)": "StruJEPA_small"})
    return out


def metric_column(df: pd.DataFrame, *, wifo: bool) -> str:
    if wifo:
        if "nmse" not in df.columns and "metric_value" in df.columns:
            df["nmse"] = df["metric_value"]
        if "nmse" in df.columns:
            return "nmse"
    return "metric_value"


def load_matformer_points(results_dir: Path, benchmark: str) -> pd.DataFrame:
    frames = []
    for path in sorted(results_dir.glob("*/matformer_subnet_points.csv")):
        df = pd.read_csv(path)
        if "benchmark" not in df.columns:
            continue
        if benchmark == "wifo":
            keep = df[df["benchmark"].astype(str).eq("wifo")].copy()
        else:
            keep = df[df["benchmark"].astype(str).eq(benchmark)].copy()
        if not keep.empty:
            frames.append(keep)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    if benchmark == "wifo" and "nmse" not in out.columns and "metric_value" in out.columns:
        out["nmse"] = out["metric_value"]
    return out


def compute_pareto_front(df: pd.DataFrame, *, x_key: str, y_key: str) -> pd.DataFrame:
    ordered = df.dropna(subset=[x_key, y_key]).sort_values([x_key, y_key, "label"], ascending=[True, True, True])
    best = float("inf")
    selected = []
    for index, row in ordered.iterrows():
        value = float(row[y_key])
        if value < best - 1e-12:
            selected.append(index)
            best = value
    return ordered.loc[selected].copy()


def build_pareto(points: pd.DataFrame, *, y_key: str, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for _, group in points.groupby(group_cols, dropna=False):
        for axis in ("latency_ms", "macs_g"):
            front = compute_pareto_front(group, x_key=axis, y_key=y_key)
            front["front_x"] = axis
            rows.append(front)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else points.head(0).copy()


def set_limits(ax, x: pd.Series, pad: float = 0.06) -> None:
    values = pd.to_numeric(x, errors="coerce").dropna()
    if values.empty:
        return
    lo = float(values.min())
    hi = float(values.max())
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    ax.set_xlim(lo - span * pad, hi + span * pad)


def set_y_limits(ax, y: pd.Series, pad: float = 0.08) -> None:
    values = pd.to_numeric(y, errors="coerce").dropna()
    if values.empty:
        return
    lo = float(values.min())
    hi = float(values.max())
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    ax.set_ylim(lo - span * pad, hi + span * pad)


def pretty_label(label: str) -> str:
    if label.startswith("mix"):
        return label
    parts = []
    for item in str(label).split("_"):
        if item.startswith("w"):
            parts.append(item.replace("w1.0", "w1"))
        elif item.startswith("d"):
            parts.append(item.replace("d1.0", "d1"))
    return "_".join(parts) if parts else str(label)


def plot_line(ax, pareto: pd.DataFrame, label: str, *, x_key: str, y_key: str, linestyle: str = "-", annotate: bool = True) -> None:
    group = pareto[(pareto["display_label"] == label) & (pareto["front_x"] == x_key)].sort_values(x_key)
    if group.empty:
        return
    style = STYLE[label]
    zorder = 30 if label in {"StruJEPA", "StruJEPA_small", "MatFormer"} else 12
    ax.plot(
        group[x_key],
        group[y_key],
        color=style["color"],
        marker=style["marker"],
        linestyle=linestyle,
        linewidth=2.6,
        markersize=7.0,
        markeredgewidth=0,
        zorder=zorder,
    )
    if not annotate:
        return
    for _, row in group.iterrows():
        ax.annotate(
            pretty_label(str(row["label"])),
            (row[x_key], row[y_key]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.2,
            color=style["color"],
            alpha=0.82,
        )


def scatter_points(ax, points: pd.DataFrame, label: str, *, x_key: str, y_key: str) -> None:
    group = points[points["display_label"] == label]
    if group.empty:
        return
    style = STYLE[label]
    ax.scatter(
        group[x_key],
        group[y_key],
        s=42,
        marker=style["marker"],
        color=style["color"],
        alpha=0.16,
        linewidths=0,
        zorder=18 if label in {"StruJEPA", "StruJEPA_small", "MatFormer"} else 5,
    )


def method_handle(label: str) -> Line2D:
    style = STYLE[label]
    return Line2D(
        [0],
        [0],
        color=style["color"],
        marker=style["marker"],
        linestyle="-",
        linewidth=2.6,
        markersize=7.0,
        markeredgewidth=0,
        label=label,
    )


def plot_non_wifo(prefix: str, title: str, ylabel: str, *, selected_dir: Path, results_dir: Path, output_dir: Path) -> None:
    selected = pd.read_csv(selected_dir / f"{prefix}_selected_ablation_points.csv")
    matformer = load_matformer_points(results_dir, prefix)
    if matformer.empty:
        return
    points = pd.concat([selected, matformer], ignore_index=True, sort=False)
    y_key = metric_column(points, wifo=False)
    pareto = build_pareto(points, y_key=y_key, group_cols=["display_label"])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=DPI, facecolor=FACE)
    fig.patch.set_facecolor(FACE)
    for ax, x_key, xlabel in zip(axes, ("latency_ms", "macs_g"), ("Inference Latency (ms)", "MACs (G)")):
        configure_axis(ax, title, xlabel, ylabel)
        for label in labels_in(points):
            scatter_points(ax, points, label, x_key=x_key, y_key=y_key)
        for label in labels_in(points):
            plot_line(ax, pareto, label, x_key=x_key, y_key=y_key)
        set_limits(ax, points[x_key])
        set_y_limits(ax, points[y_key])
    legend_labels = legend_labels_in(points)
    fig.legend(
        [method_handle(label) for label in legend_labels],
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=min(4, max(1, len(legend_labels))),
        frameon=False,
        fontsize=12,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.28, wspace=0.25)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"{prefix}_matformer_selected_1x2_pareto.{ext}", dpi=DPI if ext == "png" else None, facecolor=FACE)
    plt.close(fig)
    points.to_csv(output_dir / f"{prefix}_matformer_selected_points.csv", index=False)
    pareto.to_csv(output_dir / f"{prefix}_matformer_selected_pareto.csv", index=False)


def plot_wifo(*, selected_dir: Path, results_dir: Path, output_dir: Path) -> None:
    selected = normalize_wifo_labels(pd.read_csv(selected_dir / "wifo_selected_ablation_points.csv"))
    matformer = load_matformer_points(results_dir, "wifo")
    if matformer.empty:
        return
    matformer = normalize_wifo_labels(matformer)
    points = pd.concat([selected, matformer], ignore_index=True, sort=False)
    if "nmse" not in points.columns:
        points["nmse"] = points["metric_value"]
    y_key = "nmse"
    pareto = build_pareto(points, y_key=y_key, group_cols=["model", "task", "display_label"])
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=DPI, facecolor=FACE)
    fig.patch.set_facecolor(FACE)
    letters = iter(["(a)", "(b)", "(c)", "(d)"])
    for row, (task, task_title) in enumerate(TASK_ORDER):
        for col, (x_key, xlabel) in enumerate((("latency_ms", "Inference Latency (ms)"), ("macs_g", "MACs (G)"))):
            ax = axes[row][col]
            configure_axis(ax, f"{next(letters)} {task_title}", xlabel, "NMSE" if col == 0 else None)
            panel_points = points[points["task"] == task]
            panel_pareto = pareto[pareto["task"] == task]
            for model in MODEL_ORDER:
                model_points = panel_points[panel_points["model"] == model]
                model_pareto = panel_pareto[panel_pareto["model"] == model]
                for label in labels_in(model_points):
                    scatter_points(ax, model_points, label, x_key=x_key, y_key=y_key)
                for label in labels_in(model_points):
                    plot_line(
                        ax,
                        model_pareto,
                        label,
                        x_key=x_key,
                        y_key=y_key,
                        linestyle=MODEL_LINESTYLE[model],
                        annotate=False,
                    )
            set_limits(ax, panel_points[x_key])
            set_y_limits(ax, panel_points[y_key])
    method_labels = legend_labels_in(points)
    method_handles = [method_handle(label) for label in method_labels]
    model_handles = [
        Line2D([0], [0], color=TEXT, linestyle=MODEL_LINESTYLE[model], linewidth=2.6, label=model)
        for model in MODEL_ORDER
    ]
    fig.legend(
        method_handles + model_handles,
        method_labels + MODEL_ORDER,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        frameon=False,
        fontsize=12,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.16, hspace=0.34, wspace=0.22)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"wifo_matformer_selected_4x2_pareto.{ext}", dpi=DPI if ext == "png" else None, facecolor=FACE)
    plt.close(fig)
    points.to_csv(output_dir / "wifo_matformer_selected_points.csv", index=False)
    pareto.to_csv(output_dir / "wifo_matformer_selected_pareto.csv", index=False)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": FACE, "axes.facecolor": FACE})
    plot_non_wifo("adafortitran", "AdaFortiTran", "MSE (dB)", selected_dir=args.selected_dir, results_dir=args.results_dir, output_dir=args.output_dir)
    plot_non_wifo("ammse", "A-MMSE", "MSE (dB)", selected_dir=args.selected_dir, results_dir=args.results_dir, output_dir=args.output_dir)
    plot_non_wifo("itransformer", "iTransformer", "MAE (normalized)", selected_dir=args.selected_dir, results_dir=args.results_dir, output_dir=args.output_dir)
    plot_wifo(selected_dir=args.selected_dir, results_dir=args.results_dir, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
