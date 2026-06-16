# -*- coding: utf-8 -*-
"""
消融实验脚本

对比GET-FWPFCM-FGS完整方法与去除各组件后的变体：
  1. Full              - 完整方法（GBPA引导 + 典型性 + 簇退化修复 + 退火 + 自适应b + 权重正则化）
  2. w/o GBPA          - 去除GBPA引导（使用均匀特征权重初始化）
  3. w/o Typicality     - 去除典型性（b=0，退化为FWFCM + GBPA）
  4. w/o Degeneration   - 去除簇退化修复
  5. w/o Anneal         - 去除模糊指数退火
  6. w/o AdaptiveB      - 去除自适应b参数（使用固定b值，不做三因子自适应缩减）
  7. w/o WeightReg      - 去除高维权重正则化和权重平滑（在_update_weights中跳过正则化和平滑）
  8. DBSCAN+German-TANK+FWPFCM - 新增改进算法（German Tank 规模估计）

统一指标：ACC(匈牙利算法), ARI, NMI
每个数据集运行10次取均值±标准差

运行方式：
  cd GET_FWPFCM_FGS_Project
  python run_ablation.py
"""

import sys
import os
import io
import time
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings('ignore')

# UTF-8输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
_REAL_STDOUT = sys.stdout

# 添加src目录
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from enhanced_gbpa import EnhancedGBPA
from fwpfcm import FWPFCM
from german_tank import RLTANK


def log(msg, end='\n'):
    """安全打印，自动flush"""
    _REAL_STDOUT.write(msg + end)
    _REAL_STDOUT.flush()


def hungarian_accuracy(y_true, y_pred):
    """匈牙利算法准确率"""
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    n_true = len(true_labels)
    n_pred = len(pred_labels)
    n = max(n_true, n_pred)
    
    cost_matrix = np.zeros((n, n))
    for i, tl in enumerate(true_labels):
        for j, pl in enumerate(pred_labels):
            cost_matrix[i, j] = -np.sum((y_true == tl) & (y_pred == pl))
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    label_map = {}
    for i, j in zip(row_ind, col_ind):
        if i < n_true and j < n_pred:
            label_map[pred_labels[j]] = true_labels[i]
    
    y_pred_mapped = np.array([label_map.get(p, -1) for p in y_pred])
    return np.mean(y_pred_mapped == y_true)


def get_dataset_params_safe(dataset_name):
    """
    优先复用 ExperimentRunner 的数据集参数；
    若依赖缺失（如 seaborn）导致导入失败，则回退到内置默认值。
    """
    try:
        from experiment_runner import ExperimentRunner
        return ExperimentRunner.get_dataset_params(dataset_name)
    except Exception:
        # 轻量回退配置，保证 run_ablation 可独立运行
        fallback = {
            'm': 2.0,
            'eta': 2.0,
            'lambda_w': 0.05,
            'max_iter': 200,
            'n_init': 5,
            'weight_method': 'ratio',
            'anneal_m': False,
            'a': 1.0,
            'b': 0.1,
            'weight_beta': 2.0,
            'warmup_iter': 15
        }
        return fallback


def run_ablation_variant(X_train, X_test, y_train, y_test, n_clusters, random_state,
                         dataset_name, variant='full', tank_overrides=None):
    """
    运行一个消融变体
    
    variant:
      'full'            - 完整方法
      'no_gbpa'         - 去除GBPA引导（均匀权重初始化）
      'no_typicality'   - 去除典型性（b=0）
      'no_degen_fix'    - 去除簇退化修复
      'no_anneal'       - 去除退火
      'no_adaptive_b'   - 去除自适应b参数（跳过_compute_adaptive_b，使用固定b值）
      'no_weight_reg'   - 去除高维权重正则化和权重平滑
      'dbscan_rl_tank'  - DBSCAN+German-TANK+FWPFCM 改进算法
    """
    ds_params = get_dataset_params_safe(dataset_name)
    
    # 基础参数
    m = ds_params.get('m', 2.0)
    eta = ds_params.get('eta', 2.0)
    lambda_w = ds_params.get('lambda_w', 0.05)
    max_iter = ds_params.get('max_iter', 200)
    n_init = ds_params.get('n_init', 5)
    weight_method = ds_params.get('weight_method', 'ratio')
    anneal_m = ds_params.get('anneal_m', False)
    a = ds_params.get('a', 1.0)
    b = ds_params.get('b', 0.01)
    weight_beta = ds_params.get('weight_beta', 2.0)
    warmup_iter = ds_params.get('warmup_iter', 15)
    
    # 根据变体调整参数
    use_gbpa = True
    use_dbscan_rl_tank = False
    
    if variant == 'no_gbpa':
        use_gbpa = False
    elif variant == 'no_typicality':
        b = 0.0  # 去除典型性
    elif variant == 'no_anneal':
        anneal_m = False  # 强制关闭退火
    elif variant == 'dbscan_rl_tank':
        use_dbscan_rl_tank = True
    
    # 静默训练
    _old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        # DBSCAN+German-TANK 预处理（可选）
        if use_dbscan_rl_tank:
            # 默认与历史较好单跑 rl_tank_only_20260505_032709 对齐（绝对阈值 + 窄自适应带）。
            # 分位数 / hybrid 仍可在 german_tank 中通过 tank_overrides 打开。
            tank_cfg = {
                'min_samples': 5,
                'k_neighbors': min(12, max(4, X_train.shape[0] // 20)),
                'adaptive_enable': True,
                'use_percentile_thresholds': False,
                'uncertainty_threshold': 0.65,
                'open_ratio_threshold': 0.55,
                'denoise_strength': 0.40,
                'unknown_strength': 0.15,
                'gate_noise_max': 0.12,
                'gate_use_mean_uncertainty_band': True,
                'gate_uncertainty_min': 0.085,
                'gate_uncertainty_max': 0.11,
                'gate_min_features': 5,
                'gate_max_features': 8,
                'gate_max_samples': 1000,
                'random_state': random_state,
            }
            if tank_overrides:
                tank_cfg.update(tank_overrides)
            tank = RLTANK(
                **tank_cfg
            )
            X_train_used, _ = tank.fit_transform(X_train)
            X_test_used, _ = tank.transform(X_test)
        else:
            X_train_used = X_train
            X_test_used = X_test

        # GBPA
        gbpa_weights = None
        m_empty_train = None
        if use_gbpa:
            gbpa = EnhancedGBPA(beta=1.5, min_samples=5, epsilon=1e-10)
            gbpa.train_models(X_train_used, y_train)
            _, m_empty_train = gbpa.calculate_gbpa(X_train_used)
        
        # FWPFCM
        fwpfcm = FWPFCM(
            n_clusters=n_clusters, m=m, eta=eta, lambda_w=lambda_w,
            max_iter=max_iter, tol=1e-6, random_state=random_state,
            n_init=n_init, weight_method=weight_method, anneal_m=anneal_m,
            a=a, b=b, weight_beta=weight_beta, warmup_iter=warmup_iter
        )
        
        if variant == 'no_degen_fix':
            # 猴子补丁：禁用簇退化修复
            fwpfcm._fix_degenerate_clusters = lambda *args, **kwargs: 0
        
        if variant == 'no_adaptive_b':
            # 猴子补丁：禁用自适应b参数
            # _compute_adaptive_b 返回的是自适应后的b值，直接跳过使用固定b
            fwpfcm._compute_adaptive_b = lambda *args, **kwargs: fwpfcm.b
        
        if variant == 'no_weight_reg':
            # 猴子补丁：用原始_update_weights替换（去除高维正则化和平滑）
            # 保存原始方法引用
            original_update = fwpfcm._update_weights
            
            def _update_weights_no_reg(X, current_m=None):
                """去除高维正则化和权重平滑的权重更新"""
                N, D = X.shape
                
                # 仅做标准比率法权重更新，不做正则化和平滑
                U = fwpfcm.U
                T = fwpfcm.T
                centers = fwpfcm.centers
                m_val = current_m if current_m is not None else fwpfcm.m
                eta_val = fwpfcm.eta
                a_val = fwpfcm.a
                b_val = fwpfcm.b
                beta = fwpfcm.weight_beta
                
                # 计算各维度的加权离散度 D_j
                D_j = np.zeros(D)
                for j in range(D):
                    for i in range(fwpfcm.n_clusters):
                        w_it = a_val * (U[i] ** m_val) + b_val * (T[i] ** eta_val)
                        D_j[j] += np.sum(w_it * ((X[:, j] - centers[i, j]) ** 2))
                
                D_j = np.fmax(D_j, np.finfo(float).eps)
                D_mean = np.mean(D_j)
                if D_mean > 0:
                    D_j = D_j / D_mean
                
                W = np.zeros(D)
                expo = 1.0 / (beta - 1.0)
                for j in range(D):
                    ratios = (D_j[j] / D_j) ** expo
                    den = np.sum(ratios)
                    W[j] = 1.0 / den if den > 0 else 1.0 / D
                
                w_sum = np.sum(W)
                W = W / w_sum if w_sum > 0 else np.ones(D) / D
                
                # 不做高维正则化，不做权重平滑，直接返回
                fwpfcm.W = W
                return W
            
            fwpfcm._update_weights = _update_weights_no_reg
        
        if use_gbpa:
            fwpfcm.fit(X_train_used, y_train=y_train, gbpa_empty_mass=m_empty_train)
        else:
            fwpfcm.fit(X_train_used)  # 不传GBPA参数，使用均匀权重
        
    finally:
        sys.stdout = _old
    
    preds = fwpfcm.predict(X_test_used)
    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


def main():
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout
    
    log("=" * 90)
    log("  消融实验：GET-FWPFCM-FGS 各组件贡献度分析（7个变体）")
    log("=" * 90)
    
    dataset_configs = [
        ('Iris', 'load_iris'),
        ('Glass', 'load_glass'),
        ('Seeds', 'load_seeds'),
        ('Haberman', 'load_haberman'),
        ('WDBC', 'load_wdbc'),
        ('Robot', 'load_robot'),
        ('Knowledge', 'load_knowledge')
    ]
    
    variants = [
        ('Full',             'full'),
        ('w/o GBPA',         'no_gbpa'),
        ('w/o Typicality',   'no_typicality'),
        ('w/o DegenFix',     'no_degen_fix'),
        ('w/o Anneal',       'no_anneal'),
        ('w/o AdaptiveB',    'no_adaptive_b'),
        ('w/o WeightReg',    'no_weight_reg'),
        ('DBSCAN+German-TANK+FWPFCM', 'dbscan_rl_tank'),
    ]
    
    n_runs = 10
    test_ratio = 0.3
    total_tasks = len(dataset_configs) * n_runs * len(variants)
    completed = 0
    start_time = time.time()
    
    all_results = []
    
    for ds_idx, (ds_name, load_func) in enumerate(dataset_configs):
        log(f"\n{'='*70}")
        log(f"  [{ds_idx+1}/7] 数据集: {ds_name}")
        log(f"{'='*70}")
        
        try:
            loader = DataLoader(data_dir='data')
            _old = sys.stdout
            sys.stdout = io.StringIO()
            try:
                X, y = getattr(loader, load_func)(normalize=True)
            finally:
                sys.stdout = _old
            
            n_clusters = len(np.unique(y))
            log(f"  样本数={X.shape[0]}, 特征数={X.shape[1]}, 类别数={n_clusters}")
            
            variant_results = {name: {'acc': [], 'ari': [], 'nmi': []} for name, _ in variants}
            
            for run_id in range(n_runs):
                seed = 42 + run_id
                loader.data = X
                loader.labels = y
                X_train, X_test, y_train, y_test = loader.split_train_test(
                    test_ratio=test_ratio, random_state=seed
                )
                
                log(f"\n  [运行 {run_id+1}/{n_runs}] seed={seed}")
                
                for var_name, var_key in variants:
                    t0 = time.time()
                    try:
                        acc, ari, nmi = run_ablation_variant(
                            X_train, X_test, y_train, y_test, n_clusters, seed,
                            ds_name, variant=var_key
                        )
                        variant_results[var_name]['acc'].append(acc)
                        variant_results[var_name]['ari'].append(ari)
                        variant_results[var_name]['nmi'].append(nmi)
                        
                        completed += 1
                        dt = time.time() - t0
                        pct = completed / total_tasks * 100
                        elapsed = time.time() - start_time
                        eta = elapsed / completed * (total_tasks - completed)
                        eta_min, eta_sec = int(eta // 60), int(eta % 60)
                        
                        log(f"    {var_name:<20} ACC={acc:.4f} ARI={ari:.4f} NMI={nmi:.4f}  "
                            f"({dt:.1f}s) [{pct:5.1f}% ETA {eta_min}m{eta_sec:02d}s]")
                    except Exception as e:
                        completed += 1
                        log(f"    {var_name:<20} 失败: {e}")
                        variant_results[var_name]['acc'].append(np.nan)
                        variant_results[var_name]['ari'].append(np.nan)
                        variant_results[var_name]['nmi'].append(np.nan)
            
            # 收集结果
            for var_name, _ in variants:
                for run_id in range(n_runs):
                    all_results.append({
                        'Dataset': ds_name,
                        'Variant': var_name,
                        'Run': run_id + 1,
                        'ACC': variant_results[var_name]['acc'][run_id],
                        'ARI': variant_results[var_name]['ari'][run_id],
                        'NMI': variant_results[var_name]['nmi'][run_id]
                    })
            
            # 数据集汇总
            log(f"\n  [{ds_name}] 消融汇总:")
            log(f"  {'变体':<20} {'ACC':<20} {'ARI':<20} {'NMI':<20}")
            log(f"  {'-'*78}")
            for var_name, _ in variants:
                accs = [v for v in variant_results[var_name]['acc'] if not np.isnan(v)]
                aris = [v for v in variant_results[var_name]['ari'] if not np.isnan(v)]
                nmis = [v for v in variant_results[var_name]['nmi'] if not np.isnan(v)]
                if accs:
                    log(f"  {var_name:<20} "
                        f"{np.mean(accs):.4f}±{np.std(accs):.4f}     "
                        f"{np.mean(aris):.4f}±{np.std(aris):.4f}     "
                        f"{np.mean(nmis):.4f}±{np.std(nmis):.4f}")
        
        except Exception as e:
            log(f"  [错误] {ds_name} 失败: {e}")
            import traceback
            traceback.print_exc(file=_REAL_STDOUT)
    
    total_time = time.time() - start_time
    log(f"\n  总耗时: {int(total_time//60)}分{int(total_time%60)}秒")
    
    # ============================================================
    # 保存结果
    # ============================================================
    log("\n" + "=" * 90)
    log("  保存消融实验结果")
    log("=" * 90)
    
    results_df = pd.DataFrame(all_results)
    os.makedirs('results/ablation', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    excel_path = f'results/ablation/ablation_results_{timestamp}.xlsx'
    
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='详细结果', index=False)
        
        # 汇总表
        summary_rows = []
        for ds_name, _ in dataset_configs:
            ds_data = results_df[results_df['Dataset'] == ds_name]
            for var_name, _ in variants:
                v_data = ds_data[ds_data['Variant'] == var_name]
                acc_vals = v_data['ACC'].dropna()
                ari_vals = v_data['ARI'].dropna()
                nmi_vals = v_data['NMI'].dropna()
                if len(acc_vals) > 0:
                    summary_rows.append({
                        'Dataset': ds_name,
                        'Variant': var_name,
                        'ACC': f"{np.mean(acc_vals):.4f}±{np.std(acc_vals):.4f}",
                        'ACC_mean': np.mean(acc_vals),
                        'ARI': f"{np.mean(ari_vals):.4f}±{np.std(ari_vals):.4f}",
                        'ARI_mean': np.mean(ari_vals),
                        'NMI': f"{np.mean(nmi_vals):.4f}±{np.std(nmi_vals):.4f}",
                        'NMI_mean': np.mean(nmi_vals),
                    })
        
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_excel(writer, sheet_name='汇总表', index=False)
        
        # 论文格式透视表
        variant_names = [v[0] for v in variants]
        for metric in ['ACC', 'ARI', 'NMI']:
            pivot_data = []
            for ds_name, _ in dataset_configs:
                row = {'Dataset': ds_name}
                for var_name in variant_names:
                    mask = (summary_df['Dataset'] == ds_name) & (summary_df['Variant'] == var_name)
                    if mask.any():
                        row[var_name] = summary_df.loc[mask, metric].values[0]
                    else:
                        row[var_name] = 'N/A'
                pivot_data.append(row)
            pd.DataFrame(pivot_data).to_excel(writer, sheet_name=f'{metric}消融', index=False)
    
    log(f"\n  结果已保存到: {excel_path}")
    
    # 打印论文格式表
    log("\n" + "=" * 90)
    log("  消融实验论文格式表")
    log("=" * 90)
    
    variant_names = [v[0] for v in variants]
    for metric in ['ACC', 'ARI', 'NMI']:
        log(f"\n  ===== {metric} 消融 =====")
        header = f"  {'Dataset':<12}"
        for v in variant_names:
            header += f" {v:<20}"
        log(header)
        log(f"  {'-'*112}")
        
        for ds_name, _ in dataset_configs:
            row_str = f"  {ds_name:<12}"
            # 找Full的值作为基准
            for var_name in variant_names:
                mask = (summary_df['Dataset'] == ds_name) & (summary_df['Variant'] == var_name)
                if mask.any():
                    val = summary_df.loc[mask, metric].values[0]
                    row_str += f" {val:<20}"
                else:
                    row_str += f" {'N/A':<20}"
            log(row_str)
    
    log("\n" + "=" * 90)
    log("  消融实验完成！")
    log("=" * 90)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log("\n\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        log(f"\n\n程序出错: {e}")
        import traceback
        traceback.print_exc(file=_REAL_STDOUT)
        sys.exit(1)
