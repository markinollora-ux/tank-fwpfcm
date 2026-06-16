# -*- coding: utf-8 -*-
"""
对比实验结果可视化

读取 run_comparison.py 生成的 Excel（results/comparison/*.xlsx），
输出柱状图、热力图、箱线图等到 results/comparison/figures/

用法：直接运行（默认读取最新 xlsx）
  python visualize_comparison.py

或在下方 SCRIPT_CONFIG 中指定 input_file。
"""

import os
import sys
import glob
import warnings

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _SCRIPT_DIR

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ============================================================
# 脚本内配置 —— 直接改这里
# ============================================================

SCRIPT_CONFIG = {
    # "auto" = 自动选 results/comparison 下最新的 comparison_results_*.xlsx
    # 或写绝对/相对路径
    "input_file": "auto",
    "output_dir": "results/comparison/figures",
    # 要绘制的指标（需汇总表中有 {metric}_mean / {metric}_std）
    "metrics": ["ACC", "ARI", "NMI"],
    # 论文中重点高亮的方法名（柱/热力图中用不同颜色）
    "highlight_method": "TANK+GET-FWPFCM",
    # 若 highlight_method 不在结果里，则尝试这些别名
    "highlight_aliases": [
        "TANK+GET-FWPFCM",
        "GET-FWPFCM",
        "GET-FWPFCM-FGS",
    ],
    "dpi": 150,
    "figsize_bar": (14, 6),
    "figsize_heatmap": (12, 7),
    "figsize_box": (14, 6),
    "figsize_overall": (10, 6),
}


def setup_matplotlib():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        try:
            plt.style.use("seaborn-whitegrid")
        except OSError:
            plt.style.use("default")
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def resolve_input_file(cfg):
    path = cfg.get("input_file", "auto")
    if path != "auto":
        if not os.path.isfile(path):
            raise FileNotFoundError("找不到输入文件: {}".format(path))
        return path
    pattern = os.path.join(PROJECT_ROOT, "results", "comparison", "comparison_results_*.xlsx")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError("未找到 comparison_results_*.xlsx，请先运行 run_comparison.py")
    return max(files, key=os.path.getmtime)


def load_results(excel_path):
    summary = pd.read_excel(excel_path, sheet_name="汇总表", engine="openpyxl")
    detail = None
    try:
        detail = pd.read_excel(excel_path, sheet_name="详细结果", engine="openpyxl")
    except Exception:
        pass
    return summary, detail


def pick_highlight_method(methods, cfg):
    aliases = cfg.get("highlight_aliases") or [cfg.get("highlight_method", "")]
    preferred = cfg.get("highlight_method")
    if preferred in methods:
        return preferred
    for name in aliases:
        if name in methods:
            return name
    return None


def method_palette(methods, highlight):
    base = sns.color_palette("Set2", n_colors=max(len(methods), 3))
    palette = {}
    for i, m in enumerate(methods):
        if highlight and m == highlight:
            palette[m] = "#E74C3C"
        else:
            palette[m] = base[i % len(base)]
    return palette


def plot_grouped_bars(summary, metric, methods, highlight, cfg, out_dir):
    mean_col = "{}_mean".format(metric)
    std_col = "{}_std".format(metric)
    if mean_col not in summary.columns:
        return None

    datasets = summary["Dataset"].unique().tolist()
    sub = summary[summary["Method"].isin(methods)].copy()
    sub = sub.set_index(["Dataset", "Method"]).reindex(
        pd.MultiIndex.from_product([datasets, methods], names=["Dataset", "Method"])
    ).reset_index()

    x = np.arange(len(datasets))
    n_methods = len(methods)
    width = 0.8 / max(n_methods, 1)
    palette = method_palette(methods, highlight)

    fig, ax = plt.subplots(figsize=cfg.get("figsize_bar", (14, 6)))
    for i, method in enumerate(methods):
        part = sub[sub["Method"] == method]
        means = part[mean_col].values
        stds = part[std_col].values if std_col in part.columns else np.zeros_like(means)
        offset = (i - (n_methods - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=method,
            color=palette[method],
            edgecolor="white",
            linewidth=0.6,
            alpha=0.92,
        )
        if highlight and method == highlight:
            for bar in bars:
                bar.set_linewidth(1.5)
                bar.set_edgecolor("#922B21")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=0)
    ax.set_ylabel(metric)
    ax.set_title("{} 对比（均值 ± 标准差）".format(metric))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(4, n_methods), fontsize=9)
    ax.set_ylim(0, min(1.05, ax.get_ylim()[1] * 1.08))
    fig.tight_layout()

    out_path = os.path.join(out_dir, "bar_{}.png".format(metric.lower()))
    fig.savefig(out_path, dpi=cfg.get("dpi", 150), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_heatmap(summary, metric, methods, highlight, cfg, out_dir):
    mean_col = "{}_mean".format(metric)
    if mean_col not in summary.columns:
        return None

    pivot = summary.pivot(index="Dataset", columns="Method", values=mean_col)
    pivot = pivot.reindex(columns=[m for m in methods if m in pivot.columns])

    fig, ax = plt.subplots(figsize=cfg.get("figsize_heatmap", (12, 7)))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": mean_col},
        ax=ax,
    )
    ax.set_title("{} 热力图（数据集 × 方法）".format(metric))
    ax.set_xlabel("方法")
    ax.set_ylabel("数据集")

    if highlight and highlight in pivot.columns:
        col_idx = list(pivot.columns).index(highlight)
        ax.add_patch(
            plt.Rectangle(
                (col_idx, 0),
                1,
                len(pivot.index),
                fill=False,
                edgecolor="#E74C3C",
                linewidth=2.5,
            )
        )

    fig.tight_layout()
    out_path = os.path.join(out_dir, "heatmap_{}.png".format(metric.lower()))
    fig.savefig(out_path, dpi=cfg.get("dpi", 150), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_boxplot(detail, metric, methods, highlight, cfg, out_dir):
    if detail is None or metric not in detail.columns:
        return None

    sub = detail[detail["Method"].isin(methods)].copy()
    if sub.empty:
        return None

    palette = method_palette(methods, highlight)

    fig, ax = plt.subplots(figsize=cfg.get("figsize_box", (14, 6)))
    sns.boxplot(
        data=sub,
        x="Dataset",
        y=metric,
        hue="Method",
        hue_order=methods,
        palette=palette,
        ax=ax,
        linewidth=1.0,
    )
    ax.set_title("{} 分布（各次运行）".format(metric))
    ax.set_ylabel(metric)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=min(4, len(methods)), fontsize=9)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "box_{}.png".format(metric.lower()))
    fig.savefig(out_path, dpi=cfg.get("dpi", 150), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_overall_mean(summary, metrics, methods, highlight, cfg, out_dir):
    rows = []
    for method in methods:
        part = summary[summary["Method"] == method]
        row = {"Method": method}
        for metric in metrics:
            mean_col = "{}_mean".format(metric)
            if mean_col in part.columns:
                row[metric] = part[mean_col].mean()
        rows.append(row)
    if not rows:
        return None

    df = pd.DataFrame(rows).set_index("Method")
    df = df.reindex(methods)

    x = np.arange(len(methods))
    width = 0.25
    fig, ax = plt.subplots(figsize=cfg.get("figsize_overall", (10, 6)))

    colors = ["#3498DB", "#2ECC71", "#9B59B6"]
    for i, metric in enumerate(metrics):
        if metric not in df.columns:
            continue
        bars = ax.bar(x + (i - 1) * width, df[metric].values, width, label=metric, color=colors[i % 3], alpha=0.9)
        if highlight and highlight in df.index:
            hi = list(df.index).index(highlight)
            for j, bar in enumerate(bars):
                if j == hi:
                    bar.set_edgecolor("#E74C3C")
                    bar.set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right")
    ax.set_ylabel("均值")
    ax.set_title("各方法七数据集平均指标")
    ax.legend()
    ax.set_ylim(0, min(1.05, ax.get_ylim()[1] * 1.08))
    fig.tight_layout()

    out_path = os.path.join(out_dir, "overall_mean.png")
    fig.savefig(out_path, dpi=cfg.get("dpi", 150), bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_combined_panel(summary, metrics, methods, highlight, cfg, out_dir):
    """三指标合并一张图（论文用）。"""
    n_metrics = len(metrics)
    if n_metrics == 0:
        return None

    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5), sharey=True)
    if n_metrics == 1:
        axes = [axes]

    datasets = summary["Dataset"].unique().tolist()
    palette = method_palette(methods, highlight)

    for ax, metric in zip(axes, metrics):
        mean_col = "{}_mean".format(metric)
        if mean_col not in summary.columns:
            continue
        pivot = summary.pivot(index="Dataset", columns="Method", values=mean_col)
        pivot = pivot.reindex(index=datasets, columns=[m for m in methods if m in pivot.columns])
        x = np.arange(len(datasets))
        n_methods = len(pivot.columns)
        width = 0.8 / max(n_methods, 1)
        for i, method in enumerate(pivot.columns):
            offset = (i - (n_methods - 1) / 2.0) * width
            ax.bar(
                x + offset,
                pivot[method].values,
                width,
                label=method if metric == metrics[0] else "_nolegend_",
                color=palette.get(method, "#95A5A6"),
                alpha=0.9,
            )
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=min(4, len(methods)))
    fig.suptitle("对比实验汇总", y=1.02, fontsize=14)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "combined_metrics.png")
    fig.savefig(out_path, dpi=cfg.get("dpi", 150), bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    setup_matplotlib()
    cfg = SCRIPT_CONFIG
    excel_path = resolve_input_file(cfg)
    out_dir = cfg.get("output_dir", "results/comparison/figures")
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(PROJECT_ROOT, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("对比实验结果可视化")
    print("输入: {}".format(excel_path))
    print("输出: {}".format(out_dir))
    print("=" * 70)

    summary, detail = load_results(excel_path)
    methods = summary["Method"].unique().tolist()
    highlight = pick_highlight_method(methods, cfg)
    metrics = cfg.get("metrics", ["ACC", "ARI", "NMI"])

    print("方法: {}".format(", ".join(methods)))
    if highlight:
        print("高亮方法: {}".format(highlight))
    else:
        print("高亮方法: （未匹配，使用默认配色）")

    saved = []
    for metric in metrics:
        p = plot_grouped_bars(summary, metric, methods, highlight, cfg, out_dir)
        if p:
            saved.append(p)
            print("  已保存: {}".format(p))
        p = plot_heatmap(summary, metric, methods, highlight, cfg, out_dir)
        if p:
            saved.append(p)
            print("  已保存: {}".format(p))
        p = plot_boxplot(detail, metric, methods, highlight, cfg, out_dir)
        if p:
            saved.append(p)
            print("  已保存: {}".format(p))

    p = plot_overall_mean(summary, metrics, methods, highlight, cfg, out_dir)
    if p:
        saved.append(p)
        print("  已保存: {}".format(p))

    p = plot_combined_panel(summary, metrics, methods, highlight, cfg, out_dir)
    if p:
        saved.append(p)
        print("  已保存: {}".format(p))

    print("\n共生成 {} 张图。".format(len(saved)))
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("出错: {}".format(e))
        import traceback
        traceback.print_exc()
        sys.exit(1)
