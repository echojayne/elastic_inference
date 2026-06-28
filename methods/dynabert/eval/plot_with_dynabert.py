#!/usr/bin/env python
"""Append DynaBERT points to the selected-ablation plots without editing source plots."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


SELECTED_SOURCE = Path(
    os.environ.get("SELECTED_ABLATION_SOURCE_ROOT", "${EXPERIMENT_ROOT}/selected_ablation_clean_plots_20260517")
)
METHOD_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = METHOD_ROOT / "assets" / "performance" / "generated" / "selected_ablation_with_dynabert"
PREFIXES = ("adafortitran", "ammse", "itransformer", "wifo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-source-dir", default=str(SELECTED_SOURCE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--dynabert-points", action="append", default=[])
    return parser.parse_args()


def metric_column(df: pd.DataFrame) -> str:
    if "metric_value" in df.columns:
        return "metric_value"
    return "nmse"


def compute_pareto_front(df: pd.DataFrame, x_key: str, y_key: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    ordered = df.sort_values([x_key, y_key], ascending=[True, True]).copy()
    best = float("inf")
    selected = []
    for index, row in ordered.iterrows():
        value = float(row[y_key])
        if value < best - 1e-12:
            selected.append(index)
            best = value
    return ordered.loc[selected].copy()


def recompute_pareto(points: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    y_key = metric_column(points)
    group_cols = ["model", "display_label"]
    if prefix == "wifo":
        group_cols = ["model", "task", "display_label"]
    rows = []
    for _key, group in points.groupby(group_cols, dropna=False):
        for axis in ("latency_ms", "macs_g"):
            front = compute_pareto_front(group, axis, y_key)
            front = front.copy()
            front["front_x"] = axis
            rows.append(front)
    return pd.concat(rows, ignore_index=True, sort=False) if rows else points.iloc[0:0].copy()


def prefix_for_points(path: Path, df: pd.DataFrame) -> str:
    models = set(str(value) for value in df.get("model", pd.Series(dtype=str)).dropna().unique())
    if any(model.startswith("WiFo") for model in models):
        return "wifo"
    if "AdaFortiTran" in models:
        return "adafortitran"
    if "A-MMSE" in models:
        return "ammse"
    if "iTransformer" in models:
        return "itransformer"
    name = path.name
    for prefix in PREFIXES:
        if name.startswith(prefix):
            return prefix
    raise ValueError(f"cannot infer selected-ablation prefix for {path}")


def load_dynabert_points(paths: list[str]) -> dict[str, list[pd.DataFrame]]:
    grouped: dict[str, list[pd.DataFrame]] = {prefix: [] for prefix in PREFIXES}
    for raw in paths:
        path = Path(raw)
        df = pd.read_csv(path)
        grouped[prefix_for_points(path, df)].append(df)
    return grouped


def import_replot_module(selected_source_dir: Path) -> Any:
    module_path = selected_source_dir / "replot_selected_ablation_unified.py"
    spec = importlib.util.spec_from_file_location("replot_selected_ablation_unified_dynabert", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    args = parse_args()
    selected_source_dir = Path(args.selected_source_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dynabert_by_prefix = load_dynabert_points(args.dynabert_points)

    report: dict[str, Any] = {"output_dir": str(output_dir), "prefixes": {}}
    for prefix in PREFIXES:
        base_points = pd.read_csv(selected_source_dir / f"{prefix}_selected_ablation_points.csv")
        frames = [base_points, *dynabert_by_prefix[prefix]]
        combined = pd.concat(frames, ignore_index=True, sort=False)
        pareto = recompute_pareto(combined, prefix=prefix)
        combined_path = output_dir / f"{prefix}_selected_ablation_points.csv"
        pareto_path = output_dir / f"{prefix}_selected_ablation_pareto.csv"
        combined.to_csv(combined_path, index=False)
        pareto.to_csv(pareto_path, index=False)
        report["prefixes"][prefix] = {
            "points": str(combined_path),
            "pareto": str(pareto_path),
            "dynabert_rows": int(sum(len(df) for df in dynabert_by_prefix[prefix])),
            "total_rows": int(len(combined)),
        }

    replot = import_replot_module(selected_source_dir)
    replot.OUT_DIR = output_dir
    replot.STYLE["DynaBERT"] = {"color": "#6f2dbd", "marker": "P"}
    replot.PLOT_DRAW_ORDER = ["original", "previous StruJEPA", "DynaBERT", "StruJEPA"]
    replot.LEGEND_ORDER = ["StruJEPA", "DynaBERT", "original", "previous StruJEPA"]
    replot.plot_1x2("adafortitran", "AdaFortiTran", "MSE dB (lower is better)")
    replot.plot_1x2("ammse", "A-MMSE", "MSE dB (lower is better)")
    replot.plot_1x2("itransformer", "iTransformer", "MAE (lower is better)")
    replot.plot_wifo()

    report["plots"] = {
        "adafortitran": str(output_dir / "adafortitran_selected_ablation_1x2_pareto.png"),
        "ammse": str(output_dir / "ammse_selected_ablation_1x2_pareto.png"),
        "itransformer": str(output_dir / "itransformer_selected_ablation_1x2_pareto.png"),
        "wifo": str(output_dir / "wifo_selected_ablation_4x2_pareto.png"),
    }
    report_path = output_dir / "dynabert_plot_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
