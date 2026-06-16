# -*- coding: utf-8 -*-
"""快速验证对比实验脚本 - 仅Iris数据集，2次运行"""
import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# 导入主脚本的所有函数
from run_comparison import (
    hungarian_accuracy, 
    run_kmeans, run_fcm, run_pfcm, run_fwfcm, run_fwpfcm, run_get_fwpfcm_fgs,
    DataLoader
)
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("  快速验证：Iris数据集，2次运行")
print("=" * 70)

loader = DataLoader(data_dir='data')
X, y = loader.load_iris(normalize=True)
n_clusters = len(np.unique(y))

method_names = ['KMeans', 'FCM', 'PFCM', 'FWFCM', 'FWPFCM', 'GET-FWPFCM-FGS']
method_funcs = {
    'KMeans': lambda Xtr, Xte, ytr, yte, nc, s: run_kmeans(Xtr, Xte, yte, nc, s),
    'FCM': lambda Xtr, Xte, ytr, yte, nc, s: run_fcm(Xtr, Xte, yte, nc, s),
    'PFCM': lambda Xtr, Xte, ytr, yte, nc, s: run_pfcm(Xtr, Xte, yte, nc, s),
    'FWFCM': lambda Xtr, Xte, ytr, yte, nc, s: run_fwfcm(Xtr, Xte, yte, nc, s),
    'FWPFCM': lambda Xtr, Xte, ytr, yte, nc, s: run_fwpfcm(Xtr, Xte, yte, nc, s),
    'GET-FWPFCM-FGS': lambda Xtr, Xte, ytr, yte, nc, s: run_get_fwpfcm_fgs(Xtr, Xte, ytr, yte, nc, s, 'Iris'),
}

results = {m: {'acc': [], 'ari': [], 'nmi': []} for m in method_names}

for run_id in range(2):
    seed = 42 + run_id
    loader.data = X
    loader.labels = y
    X_train, X_test, y_train, y_test = loader.split_train_test(test_ratio=0.3, random_state=seed)
    
    print(f"\n--- 运行 {run_id+1}/2 (seed={seed}) ---")
    
    for method in method_names:
        try:
            acc, ari, nmi = method_funcs[method](X_train, X_test, y_train, y_test, n_clusters, seed)
            results[method]['acc'].append(acc)
            results[method]['ari'].append(ari)
            results[method]['nmi'].append(nmi)
            print(f"  {method:<20} ACC={acc:.4f}  ARI={ari:.4f}  NMI={nmi:.4f}")
        except Exception as e:
            print(f"  {method:<20} 失败: {e}")
            import traceback
            traceback.print_exc()

print(f"\n{'='*70}")
print(f"  汇总")
print(f"{'='*70}")
print(f"  {'方法':<20} {'ACC':<20} {'ARI':<20} {'NMI':<20}")
print(f"  {'-'*78}")
for method in method_names:
    accs = results[method]['acc']
    aris = results[method]['ari']
    nmis = results[method]['nmi']
    if accs:
        print(f"  {method:<20} {np.mean(accs):.4f}±{np.std(accs):.4f}     "
              f"{np.mean(aris):.4f}±{np.std(aris):.4f}     "
              f"{np.mean(nmis):.4f}±{np.std(nmis):.4f}")

print("\n验证完成！")
