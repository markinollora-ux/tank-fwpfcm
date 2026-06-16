# -*- coding: utf-8 -*-
import io
import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime

from run_ablation import run_ablation_variant

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_loader import DataLoader


CONFIG = {
    "datasets": [
        ("Iris", "load_iris"),
        ("Glass", "load_glass"),
        ("Seeds", "load_seeds"),
        ("Haberman", "load_haberman"),
        ("WDBC", "load_wdbc"),
        ("Robot", "load_robot"),
        ("Knowledge", "load_knowledge"),
    ],
    "n_runs": 2,
    "test_ratio": 0.3,
    "candidates": [
        {"use_percentile_thresholds": False, "adaptive_enable": False, "uncertainty_threshold": 0.55, "open_ratio_threshold": 0.45, "denoise_strength": 0.50, "unknown_strength": 0.28},
        {"use_percentile_thresholds": False, "adaptive_enable": False, "uncertainty_threshold": 0.60, "open_ratio_threshold": 0.45, "denoise_strength": 0.45, "unknown_strength": 0.20},
        {"use_percentile_thresholds": False, "adaptive_enable": False, "uncertainty_threshold": 0.65, "open_ratio_threshold": 0.55, "denoise_strength": 0.40, "unknown_strength": 0.15},
        {"use_percentile_thresholds": False, "adaptive_enable": False, "uncertainty_threshold": 0.55, "open_ratio_threshold": 0.35, "denoise_strength": 0.45, "unknown_strength": 0.22},
        {"use_percentile_thresholds": False, "adaptive_enable": False, "uncertainty_threshold": 0.60, "open_ratio_threshold": 0.35, "denoise_strength": 0.40, "unknown_strength": 0.18},
        {"use_percentile_thresholds": False, "adaptive_enable": True, "uncertainty_threshold": 0.58, "open_ratio_threshold": 0.45, "denoise_strength": 0.45, "unknown_strength": 0.22,
         "gate_use_mean_uncertainty_band": True, "gate_noise_max": 0.16, "gate_uncertainty_min": 0.09, "gate_uncertainty_max": 0.14, "gate_max_features": 12, "gate_max_samples": 1200},
    ],
}


def main():
    datasets = CONFIG["datasets"]
    n_runs = int(CONFIG["n_runs"])
    test_ratio = float(CONFIG["test_ratio"])
    candidates = CONFIG["candidates"]

    print("German-TANK 参数搜索开始")
    baseline_cache = []

    # baseline cache: Full
    for ds_name, load_func in datasets:
        loader = DataLoader(data_dir="data")
        old = sys.stdout
        sys.stdout = io.StringIO()
        try:
            X, y = getattr(loader, load_func)(normalize=True)
        finally:
            sys.stdout = old
        n_clusters = len(np.unique(y))
        for run_id in range(n_runs):
            seed = 42 + run_id
            loader.data, loader.labels = X, y
            X_train, X_test, y_train, y_test = loader.split_train_test(test_ratio=test_ratio, random_state=seed)
            acc, ari, nmi = run_ablation_variant(
                X_train, X_test, y_train, y_test, n_clusters, seed, ds_name, variant="full"
            )
            baseline_cache.append(
                {
                    "Dataset": ds_name,
                    "Run": run_id + 1,
                    "ACC_full": acc,
                    "ARI_full": ari,
                    "NMI_full": nmi,
                    "split": (X_train, X_test, y_train, y_test, n_clusters, seed),
                }
            )

    rows = []
    for ci, cand in enumerate(candidates, start=1):
        print(f"  evaluating {ci}/{len(candidates)}: {cand}")
        deltas = []
        for item in baseline_cache:
            X_train, X_test, y_train, y_test, n_clusters, seed = item["split"]
            acc, ari, nmi = run_ablation_variant(
                X_train,
                X_test,
                y_train,
                y_test,
                n_clusters,
                seed,
                item["Dataset"],
                variant="dbscan_rl_tank",
                tank_overrides=cand,
            )
            deltas.append((acc - item["ACC_full"], ari - item["ARI_full"], nmi - item["NMI_full"]))
        d = np.array(deltas, dtype=float)
        row = {
            "candidate": json.dumps(cand, ensure_ascii=False),
            "dACC": float(np.mean(d[:, 0])),
            "dARI": float(np.mean(d[:, 1])),
            "dNMI": float(np.mean(d[:, 2])),
        }
        row["score"] = row["dACC"] + row["dARI"] + row["dNMI"]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["score", "dARI", "dACC"], ascending=False).reset_index(drop=True)
    os.makedirs("results/ablation", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f"results/ablation/german_tank_tuning_{ts}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="ranking", index=False)
    print(df.head(6).to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
