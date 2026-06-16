# -*- coding: utf-8 -*-
"""
RL-TANK 内部模块消融脚本（仅 DBSCAN+RL-TANK+FWPFCM）。

目标：
- 验证 DoubleQ / 优先采样 / 置信度缩放的贡献
- 统一下游 FWPFCM 设置，仅替换 RL-TANK 模块开关
"""

import io
import os
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime

from run_ablation import run_ablation_variant

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_loader import DataLoader


SCRIPT_CONFIG = {
    "datasets": [
        ("Iris", "load_iris"),
        ("Glass", "load_glass"),
        ("Seeds", "load_seeds"),
        ("Haberman", "load_haberman"),
        ("WDBC", "load_wdbc"),
        ("Robot", "load_robot"),
        ("Knowledge", "load_knowledge"),
    ],
    "n_runs": 5,
    "test_ratio": 0.3,
    "variants": [
        ("RL-TANK(Full)", {}),
        ("w/o DoubleQ", {"use_double_q": False}),
        ("w/o PrioritySampling", {"use_priority_sampling": False}),
        ("w/o ConfidenceScaling", {"use_confidence_scaling": False}),
    ],
}


def main():
    datasets = SCRIPT_CONFIG["datasets"]
    n_runs = int(SCRIPT_CONFIG["n_runs"])
    test_ratio = float(SCRIPT_CONFIG["test_ratio"])
    variants = SCRIPT_CONFIG["variants"]

    print("=" * 92)
    print("  RL-TANK 内部模块消融（DoubleQ / PrioritySampling / ConfidenceScaling）")
    print("=" * 92)

    total_tasks = len(datasets) * n_runs * len(variants)
    done = 0
    t_start = time.time()
    rows = []

    for ds_idx, (ds_name, load_func) in enumerate(datasets):
        print(f"\n{'=' * 72}")
        print(f"  [{ds_idx + 1}/{len(datasets)}] Dataset: {ds_name}")
        print(f"{'=' * 72}")

        loader = DataLoader(data_dir="data")
        old = sys.stdout
        sys.stdout = io.StringIO()
        try:
            X, y = getattr(loader, load_func)(normalize=True)
        finally:
            sys.stdout = old
        n_clusters = len(np.unique(y))
        print(f"  样本数={X.shape[0]}, 特征数={X.shape[1]}, 类别数={n_clusters}")

        for run_id in range(n_runs):
            seed = 42 + run_id
            loader.data = X
            loader.labels = y
            X_train, X_test, y_train, y_test = loader.split_train_test(test_ratio=test_ratio, random_state=seed)

            for var_name, tank_overrides in variants:
                t0 = time.time()
                try:
                    acc, ari, nmi = run_ablation_variant(
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        n_clusters,
                        seed,
                        ds_name,
                        variant="dbscan_rl_tank",
                        tank_overrides=tank_overrides,
                    )
                except Exception as exc:
                    print(f"  [Run {run_id + 1}/{n_runs}] {var_name} 失败: {exc}")
                    acc, ari, nmi = np.nan, np.nan, np.nan

                done += 1
                elapsed = time.time() - t_start
                eta = elapsed / max(done, 1) * (total_tasks - done)
                print(
                    f"  [Run {run_id + 1}/{n_runs}] {var_name:<24} "
                    f"ACC={acc:.4f} ARI={ari:.4f} NMI={nmi:.4f} "
                    f"({time.time() - t0:.1f}s) [进度 {done}/{total_tasks}, ETA {int(eta//60)}m{int(eta%60):02d}s]"
                )

                rows.append(
                    {
                        "Dataset": ds_name,
                        "Run": run_id + 1,
                        "Variant": var_name,
                        "ACC": acc,
                        "ARI": ari,
                        "NMI": nmi,
                    }
                )

    df = pd.DataFrame(rows)
    summary = df.groupby(["Dataset", "Variant"], as_index=False).agg(
        ACC_mean=("ACC", "mean"),
        ACC_std=("ACC", "std"),
        ARI_mean=("ARI", "mean"),
        ARI_std=("ARI", "std"),
        NMI_mean=("NMI", "mean"),
        NMI_std=("NMI", "std"),
    )

    global_summary = df.groupby(["Variant"], as_index=False).agg(
        ACC_mean=("ACC", "mean"),
        ARI_mean=("ARI", "mean"),
        NMI_mean=("NMI", "mean"),
    )
    base = global_summary[global_summary["Variant"] == "RL-TANK(Full)"]
    if not base.empty:
        b_acc = float(base["ACC_mean"].iloc[0])
        b_ari = float(base["ARI_mean"].iloc[0])
        b_nmi = float(base["NMI_mean"].iloc[0])
        global_summary["dACC_vs_full"] = global_summary["ACC_mean"] - b_acc
        global_summary["dARI_vs_full"] = global_summary["ARI_mean"] - b_ari
        global_summary["dNMI_vs_full"] = global_summary["NMI_mean"] - b_nmi

    os.makedirs("results/ablation", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_xlsx = f"results/ablation/rl_tank_module_ablation_{ts}.xlsx"
    out_md = f"results/ablation/rl_tank_module_ablation_{ts}.md"

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="详细结果", index=False)
        summary.to_excel(writer, sheet_name="数据集汇总", index=False)
        global_summary.to_excel(writer, sheet_name="全局对比", index=False)

    lines = [
        "# RL-TANK 内部模块消融结果",
        "",
        f"- 数据集数量: `{len(datasets)}`",
        f"- 每个数据集运行次数: `{n_runs}`",
        "",
        "## 全局均值对比（跨数据集+多次运行）",
        "",
        "| Variant | ACC | ARI | NMI | ΔACC vs Full | ΔARI vs Full | ΔNMI vs Full |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in global_summary.iterrows():
        lines.append(
            f"| {row['Variant']} | {row['ACC_mean']:.4f} | {row['ARI_mean']:.4f} | {row['NMI_mean']:.4f} | "
            f"{row.get('dACC_vs_full', np.nan):.4f} | {row.get('dARI_vs_full', np.nan):.4f} | {row.get('dNMI_vs_full', np.nan):.4f} |"
        )
    lines.extend(
        [
            "",
            "## 输出文件",
            "",
            f"- Excel: `{out_xlsx}`",
            f"- Markdown: `{out_md}`",
        ]
    )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "=" * 92)
    print("  RL-TANK 内部模块消融完成")
    print("=" * 92)
    print(f"  Excel: {out_xlsx}")
    print(f"  Report: {out_md}")


if __name__ == "__main__":
    main()
