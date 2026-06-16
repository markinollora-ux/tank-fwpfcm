import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import DataLoader
from pipeline import GETPipeline


DATASET_CONFIGS = [
    ("Iris", "load_iris"),
    ("Glass", "load_glass"),
    ("Seeds", "load_seeds"),
    ("Haberman", "load_haberman"),
    ("WDBC", "load_wdbc"),
    ("Robot", "load_robot"),
    ("Knowledge", "load_knowledge"),
]


VARIANTS = [
    {
        "name": "baseline_single",
        "gbpa": {"evidence_mode": "single"},
        "fwpfcm": {"enable_degenerate_fix": True, "enable_entropy_monitor": True},
    },
    {
        "name": "pairwise_mode",
        "gbpa": {"evidence_mode": "pairwise", "pairwise_scale": 0.2},
        "fwpfcm": {"enable_degenerate_fix": True, "enable_entropy_monitor": True},
    },
    {
        "name": "no_degenerate_fix",
        "gbpa": {"evidence_mode": "single"},
        "fwpfcm": {"enable_degenerate_fix": False, "enable_entropy_monitor": True},
    },
    {
        "name": "no_entropy_monitor",
        "gbpa": {"evidence_mode": "single"},
        "fwpfcm": {"enable_degenerate_fix": True, "enable_entropy_monitor": False},
    },
]

SCRIPT_CONFIG = {
    # 每个数据集/变体重复运行次数
    "runs": 5,
    # "all" 或 逗号分隔字符串，如 "Iris,Glass,Robot"
    "datasets": "all",
    # 是否启用命令行参数覆盖脚本配置
    "enable_cli_override": True,
}


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def open_world_split(X, y, unknown_class, test_ratio=0.3, random_state=42):
    """
    开放世界划分：
    - 训练集：仅已知类
    - 测试集：已知类测试子集 + 全部未知类样本
    """
    unknown_mask = y == unknown_class
    known_mask = ~unknown_mask

    X_known, y_known = X[known_mask], y[known_mask]
    X_unknown, y_unknown = X[unknown_mask], y[unknown_mask]

    Xk_train, Xk_test, yk_train, yk_test = train_test_split(
        X_known,
        y_known,
        test_size=test_ratio,
        random_state=random_state,
        stratify=y_known,
    )

    # 重映射已知类标签为连续整数，便于后续统计
    known_classes = sorted(np.unique(yk_train))
    label_map = {c: i for i, c in enumerate(known_classes)}
    yk_train_mapped = np.array([label_map[v] for v in yk_train])
    yk_test_mapped = np.array([label_map[v] for v in yk_test])

    # 测试集拼接：已知测试 + 未知全部
    X_test = np.vstack([Xk_test, X_unknown])
    y_test_open = np.concatenate([yk_test_mapped, -np.ones(len(y_unknown), dtype=int)])

    return Xk_train, yk_train_mapped, X_test, y_test_open, len(known_classes)


def evaluate_unknown(y_true_open, unknown_pred_labels):
    y_true_unknown = y_true_open == -1
    y_pred_unknown = unknown_pred_labels >= 0

    tp = np.sum(y_true_unknown & y_pred_unknown)
    fp = np.sum((~y_true_unknown) & y_pred_unknown)
    fn = np.sum(y_true_unknown & (~y_pred_unknown))

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return precision, recall, f1


def run_variant_once(X_train, y_train, X_test, y_test_open, n_clusters, variant, seed):
    gbpa_cfg = {
        "beta": 1.5,
        "min_samples": 5,
        "epsilon": 1e-10,
        "use_gaussian_fallback": False,
        "evidence_mode": "single",
        "pairwise_scale": 0.2,
    }
    gbpa_cfg.update(variant["gbpa"])

    fw_cfg = {
        "n_clusters": n_clusters,
        "m": 2.0,
        "eta": 2.0,
        "lambda_w": 0.05,
        "max_iter": 200,
        "tol": 1e-6,
        "random_state": seed,
        "n_init": 5,
        "weight_method": "ratio",
        "anneal_m": False,
        "a": 1.0,
        "b": 0.1,
        "weight_beta": 2.0,
        "warmup_iter": 15,
        "enable_degenerate_fix": True,
        "enable_entropy_monitor": True,
    }
    fw_cfg.update(variant["fwpfcm"])

    out = GETPipeline(gbpa_cfg, fw_cfg).run(X_train, y_train, X_test)
    pred = out["test_predictions"]
    unknown_labels = out["unknown_labels"]

    # 仅在已知子集上计算聚类指标
    known_mask = y_test_open != -1
    y_true_known = y_test_open[known_mask]
    y_pred_known = pred[known_mask]

    ari_known = adjusted_rand_score(y_true_known, y_pred_known)
    nmi_known = normalized_mutual_info_score(y_true_known, y_pred_known)
    up, ur, uf1 = evaluate_unknown(y_test_open, unknown_labels)

    model = out["fwpfcm"]
    return {
        "ari_known": ari_known,
        "nmi_known": nmi_known,
        "unknown_precision": up,
        "unknown_recall": ur,
        "unknown_f1": uf1,
        "degen_trigger_rate": model.degenerate_fix_stats.get("trigger_rate", 0.0),
        "degen_clusters_fixed": model.degenerate_fix_stats.get("clusters_fixed", 0),
        "weight_collapse_events": model.weight_monitor.get("collapse_events", 0),
    }


def summarize(df, group_cols):
    metrics = [
        "ari_known",
        "nmi_known",
        "unknown_precision",
        "unknown_recall",
        "unknown_f1",
        "degen_trigger_rate",
        "degen_clusters_fixed",
        "weight_collapse_events",
    ]
    agg = {m: ["mean", "std"] for m in metrics}
    out = df.groupby(group_cols).agg(agg).round(4)
    out.columns = [f"{c[0]}_{c[1]}" for c in out.columns]
    return out.reset_index()


def main():
    # 1) 先用脚本内配置
    runs = int(SCRIPT_CONFIG["runs"])
    datasets = str(SCRIPT_CONFIG["datasets"])

    # 2) 可选：命令行覆盖（便于临时实验）
    if SCRIPT_CONFIG.get("enable_cli_override", True):
        parser = argparse.ArgumentParser(description="Run contract ablation benchmarks.")
        parser.add_argument("--runs", type=int, default=None, help="Runs per dataset/variant")
        parser.add_argument(
            "--datasets",
            type=str,
            default=None,
            help="Comma list, e.g. Iris,Glass; default all",
        )
        args = parser.parse_args()
        if args.runs is not None:
            runs = args.runs
        if args.datasets is not None:
            datasets = args.datasets

    selected = None
    if datasets.lower() != "all":
        selected = {x.strip() for x in datasets.split(",") if x.strip()}

    loader = DataLoader(data_dir="data")
    rows = []

    for ds_name, load_func in DATASET_CONFIGS:
        if selected is not None and ds_name not in selected:
            continue

        X, y = getattr(loader, load_func)(normalize=True)
        classes = sorted(np.unique(y))
        print(f"\n=== Dataset: {ds_name} | samples={len(y)} classes={len(classes)} ===")

        for variant in VARIANTS:
            print(f"  -> Variant: {variant['name']}")
            for run_id in range(runs):
                seed = 42 + run_id
                unknown_class = classes[run_id % len(classes)]
                X_train, y_train, X_test, y_test_open, n_clusters = open_world_split(
                    X, y, unknown_class=unknown_class, test_ratio=0.3, random_state=seed
                )

                metrics = run_variant_once(
                    X_train, y_train, X_test, y_test_open, n_clusters, variant, seed
                )
                rows.append(
                    {
                        "dataset": ds_name,
                        "variant": variant["name"],
                        "run": run_id + 1,
                        "seed": seed,
                        "heldout_unknown_class": int(unknown_class),
                        **metrics,
                    }
                )
                print(
                    f"     run {run_id+1}/{runs} | "
                    f"unknown_f1={metrics['unknown_f1']:.4f} "
                    f"ari={metrics['ari_known']:.4f} nmi={metrics['nmi_known']:.4f}"
                )

    detail_df = pd.DataFrame(rows)
    summary_dataset_variant = summarize(detail_df, ["dataset", "variant"])
    summary_variant = summarize(detail_df, ["variant"])

    out_dir = os.path.join("results", "contract_ablation")
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_xlsx = os.path.join(out_dir, f"contract_ablation_{ts}.xlsx")

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        detail_df.to_excel(writer, sheet_name="detail", index=False)
        summary_dataset_variant.to_excel(writer, sheet_name="dataset_variant", index=False)
        summary_variant.to_excel(writer, sheet_name="variant_global", index=False)

    print("\n=== Global Summary ===")
    print(summary_variant.to_string(index=False))
    print(f"\nSaved: {out_xlsx}")


if __name__ == "__main__":
    main()

