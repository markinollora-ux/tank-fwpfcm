# -*- coding: utf-8 -*-
"""
仅运行 DBSCAN+German-TANK+FWPFCM 变体。

可直接修改 SCRIPT_CONFIG 中参数后运行：
  python run_rl_tank_only.py
"""

import os
import io
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime

from run_ablation import run_ablation_variant

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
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
    "n_runs": 10,
    "test_ratio": 0.3,
    "variant_name": "DBSCAN+German-TANK+FWPFCM",
    "variant_key": "dbscan_rl_tank",
}


def main():
    print("=" * 90)
    print("  German-TANK 专项复现实验（仅单变体）")
    print("=" * 90)

    datasets = SCRIPT_CONFIG["datasets"]
    n_runs = int(SCRIPT_CONFIG["n_runs"])
    test_ratio = float(SCRIPT_CONFIG["test_ratio"])
    var_name = SCRIPT_CONFIG["variant_name"]
    var_key = SCRIPT_CONFIG["variant_key"]

    all_rows = []
    total_tasks = len(datasets) * n_runs
    done = 0
    t_start = time.time()

    for ds_idx, (ds_name, load_func) in enumerate(datasets):
        print(f"\n{'=' * 70}")
        print(f"  [{ds_idx + 1}/{len(datasets)}] 数据集: {ds_name}")
        print(f"{'=' * 70}")

        loader = DataLoader(data_dir="data")
        old = sys.stdout
        sys.stdout = io.StringIO()
        try:
            X, y = getattr(loader, load_func)(normalize=True)
        finally:
            sys.stdout = old

        n_clusters = len(np.unique(y))
        print(f"  样本数={X.shape[0]}, 特征数={X.shape[1]}, 类别数={n_clusters}")

        accs, aris, nmis = [], [], []
        for run_id in range(n_runs):
            seed = 42 + run_id
            loader.data = X
            loader.labels = y
            X_train, X_test, y_train, y_test = loader.split_train_test(
                test_ratio=test_ratio, random_state=seed
            )
            t0 = time.time()
            try:
                acc, ari, nmi = run_ablation_variant(
                    X_train, X_test, y_train, y_test, n_clusters, seed, ds_name, variant=var_key
                )
            except Exception as exc:
                print(f"  [运行 {run_id + 1}/{n_runs}] 失败: {exc}")
                acc, ari, nmi = np.nan, np.nan, np.nan

            accs.append(acc)
            aris.append(ari)
            nmis.append(nmi)

            done += 1
            elapsed = time.time() - t_start
            eta = elapsed / max(done, 1) * (total_tasks - done)
            print(
                f"  [运行 {run_id + 1}/{n_runs}] ACC={acc:.4f} ARI={ari:.4f} NMI={nmi:.4f} "
                f"({time.time() - t0:.1f}s) [进度 {done}/{total_tasks}, ETA {int(eta//60)}m{int(eta%60):02d}s]"
            )

            all_rows.append(
                {
                    "Dataset": ds_name,
                    "Variant": var_name,
                    "Run": run_id + 1,
                    "ACC": acc,
                    "ARI": ari,
                    "NMI": nmi,
                }
            )

        valid_acc = [v for v in accs if not np.isnan(v)]
        valid_ari = [v for v in aris if not np.isnan(v)]
        valid_nmi = [v for v in nmis if not np.isnan(v)]
        if valid_acc:
            print(
                f"  [{ds_name}] {var_name}: "
                f"ACC={np.mean(valid_acc):.4f}±{np.std(valid_acc):.4f}, "
                f"ARI={np.mean(valid_ari):.4f}±{np.std(valid_ari):.4f}, "
                f"NMI={np.mean(valid_nmi):.4f}±{np.std(valid_nmi):.4f}"
            )

    os.makedirs("results/ablation", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_xlsx = f"results/ablation/rl_tank_only_{ts}.xlsx"
    out_md = f"results/ablation/rl_tank_only_{ts}.md"

    df = pd.DataFrame(all_rows)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="详细结果", index=False)
        summary = df.groupby(["Dataset", "Variant"], as_index=False).agg(
            ACC_mean=("ACC", "mean"),
            ACC_std=("ACC", "std"),
            ARI_mean=("ARI", "mean"),
            ARI_std=("ARI", "std"),
            NMI_mean=("NMI", "mean"),
            NMI_std=("NMI", "std"),
        )
        summary.to_excel(writer, sheet_name="汇总", index=False)

    lines = [
        "# German-TANK 单变体实验结果",
        "",
        f"- 变体: `{var_name}`",
        f"- 数据集数量: `{len(datasets)}`",
        f"- 每个数据集运行次数: `{n_runs}`",
        "",
        "## 数据集汇总",
        "",
        "| Dataset | ACC(mean±std) | ARI(mean±std) | NMI(mean±std) |",
        "|---|---:|---:|---:|",
    ]
    for ds_name, _ in datasets:
        sub = df[df["Dataset"] == ds_name]
        if len(sub) == 0:
            continue
        lines.append(
            f"| {ds_name} | "
            f"{sub['ACC'].mean():.4f}±{sub['ACC'].std():.4f} | "
            f"{sub['ARI'].mean():.4f}±{sub['ARI'].std():.4f} | "
            f"{sub['NMI'].mean():.4f}±{sub['NMI'].std():.4f} |"
        )
    lines.extend(
        [
            "",
            "## 文件",
            "",
            f"- 明细与汇总 Excel: `{out_xlsx}`",
            f"- 本报告: `{out_md}`",
        ]
    )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "=" * 90)
    print("  German-TANK 单变体实验完成")
    print("=" * 90)
    print(f"  Excel: {out_xlsx}")
    print(f"  Report: {out_md}")


if __name__ == "__main__":
    main()
