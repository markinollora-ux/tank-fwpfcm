# -*- coding: utf-8 -*-
"""
GET-FWPFCM-FGS 主程序

演示完整的流程：
1. 加载数据集
2. 使用FGS确定最优聚类数K
3. 训练GBPA模型
4. 使用GBPA引导的特征权重初始化FWPFCM
5. 计算ESC评估聚类质量
6. 可视化结果

"""

import sys
import os
import numpy as np
# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from fgs import FGS
from evidence_silhouette import EvidenceSilhouetteCoefficient
from visualization import Visualizer
from pipeline import GETPipeline


def main():
    """主函数"""
    
    print("=" * 80)
    print("GET-FWPFCM-FGS: 开放世界未知目标发现方法演示")
    print("=" * 80)
    
    # 1. 加载数据集
    print("\n[步骤 1] 加载数据集")
    print("-" * 80)
    
    loader = DataLoader(data_dir='data')
    
    # 使用Iris数据集演示
    X, y = loader.load_iris(normalize=True)
    
    print(f"\n数据集信息:")
    print(f"   样本数: {X.shape[0]}")
    print(f"   特征数: {X.shape[1]}")
    print(f"   类别数: {len(set(y))}")
    print(f"   特征名称: {', '.join(loader.feature_names)}")
    
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = loader.split_train_test(
        test_ratio=0.3, random_state=42
    )
    
    print(f"\n数据分割:")
    print(f"   训练集: {X_train.shape[0]} 样本")
    print(f"   测试集: {X_test.shape[0]} 样本")
    
    # 2. 使用FGS确定最优聚类数K
    print("\n[步骤 2] 使用FGS确定最优聚类数K")
    print("-" * 80)
    
    fgs_config = {
        'fcm': {'max_clusters': 10, 'm_exponent': 2.0},
        'fgs': {'B_monte_carlo': 5}  # 演示时使用较小的B
    }
    
    fgs = FGS(fgs_config)
    optimal_k, gap, sk = fgs.run_fgs(X_train)
    
    print(f"\nFGS结果:")
    print(f"   最优聚类数 K: {optimal_k}")
    
    # 3-4. 统一接口：GBPA -> m_empty -> FWPFCM
    print("\n[步骤 3-4] 统一流程（GBPA -> m_empty -> FWPFCM）")
    print("-" * 80)

    gbpa_cfg = {
        'beta': 1.5,
        'min_samples': 5,
        'epsilon': 1e-10,
        'use_gaussian_fallback': False,
        'evidence_mode': 'single',
        'pairwise_scale': 0.2
    }
    fwpfcm_cfg = {
        'n_clusters': optimal_k,
        'm': 2.0,
        'eta': 2.0,
        'lambda_w': 0.01,
        'max_iter': 200,
        'tol': 1e-6,
        'random_state': 42,
        'n_init': 10,
        'weight_method': 'ratio',
        'anneal_m': False,
        'a': 1.0,
        'b': 0.01,
        'weight_beta': 2.0,
        'warmup_iter': 20,
        'enable_degenerate_fix': True,
        'enable_entropy_monitor': True
    }
    pipeline = GETPipeline(gbpa_cfg, fwpfcm_cfg)
    pipeline_out = pipeline.run(X_train, y_train, X_test)

    gbpa_matrix_test = pipeline_out['gbpa_matrix_test']
    m_empty_train = pipeline_out['m_empty_train']
    m_empty_test = pipeline_out['m_empty_test']
    unknown_labels = pipeline_out['unknown_labels']
    unknown_info = pipeline_out['unknown_info']
    fwpfcm = pipeline_out['fwpfcm']
    test_predictions = pipeline_out['test_predictions']

    print(f"\nGBPA统计:")
    print(f"   训练集 m(∅): 均值={np.mean(m_empty_train):.4f}, 最大值={np.max(m_empty_train):.4f}")
    print(f"   测试集 m(∅): 均值={np.mean(m_empty_test):.4f}, 最大值={np.max(m_empty_test):.4f}")
    
    print(f"\nFWPFCM结果:")
    print(f"   迭代次数: {fwpfcm.n_iter}")
    print(f"   最终目标函数值: {fwpfcm.J_history[-1]:.4f}")
    print(f"   特征权重: {', '.join([f'{w:.3f}' for w in fwpfcm.W])}")
    print(f"   退化簇触发率: {fwpfcm.degenerate_fix_stats.get('trigger_rate', 0.0):.2%}")
    print(f"   权重坍缩事件数: {fwpfcm.weight_monitor.get('collapse_events', 0)}")
    
    # 5. 计算ESC评估聚类质量
    print("\n[步骤 5] 计算ESC评估聚类质量")
    print("-" * 80)
    
    esc_evaluator = EvidenceSilhouetteCoefficient(epsilon=1e-10)
    esc_mean, _ = esc_evaluator.compute_esc(
        test_predictions,
        gbpa_matrix_test,
        sample_ratio=1.0
    )
    
    # 计算传统指标
    from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score
    from scipy.optimize import linear_sum_assignment
    
    # 匈牙利算法标签对齐
    def hungarian_accuracy(y_true, y_pred):
        """使用匈牙利算法找到最优标签映射后计算准确率"""
        true_labels = np.unique(y_true)
        pred_labels = np.unique(y_pred)
        n_true = len(true_labels)
        n_pred = len(pred_labels)
        n = max(n_true, n_pred)
        
        # 构建代价矩阵（取负使最大匹配变为最小代价）
        cost_matrix = np.zeros((n, n))
        for i, tl in enumerate(true_labels):
            for j, pl in enumerate(pred_labels):
                cost_matrix[i, j] = -np.sum((y_true == tl) & (y_pred == pl))
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 构建映射
        label_map = {}
        for i, j in zip(row_ind, col_ind):
            if i < n_true and j < n_pred:
                label_map[pred_labels[j]] = true_labels[i]
        
        # 重映射预测标签
        y_pred_mapped = np.array([label_map.get(p, -1) for p in y_pred])
        return np.mean(y_pred_mapped == y_true)
    
    accuracy = hungarian_accuracy(y_test, test_predictions)
    ari = adjusted_rand_score(y_test, test_predictions)
    nmi = normalized_mutual_info_score(y_test, test_predictions)
    
    print(f"\n聚类质量评估:")
    print(f"   准确率: {accuracy:.4f}")
    print(f"   调整兰德指数 (ARI): {ari:.4f}")
    print(f"   归一化互信息 (NMI): {nmi:.4f}")
    print(f"   证据轮廓系数 (ESC): {esc_mean:.4f}")
    
    # 6. 可视化结果
    print("\n[步骤 6] 可视化结果")
    print("-" * 80)
    
    viz = Visualizer(figsize=(12, 6))
    
    # 创建结果目录
    os.makedirs('results/figures', exist_ok=True)
    
    # 绘制聚类散点图
    viz.plot_clustering_scatter(
        X_test, test_predictions,
        title="FWPFCM聚类结果",
        save_path='results/figures/clustering_scatter.png'
    )
    
    # 绘制m(∅)分布
    viz.plot_m_empty_histogram(
        m_empty_test,
        threshold=unknown_info['threshold'],
        title="测试集m(∅)分布",
        save_path='results/figures/m_empty_distribution.png'
    )
    
    # 绘制特征权重
    viz.plot_feature_weights(
        fwpfcm.W,
        feature_names=loader.feature_names,
        title="特征权重分布",
        save_path='results/figures/feature_weights.png'
    )
    
    # 绘制FGS曲线
    K_range = np.arange(1, fgs_config['fcm']['max_clusters'] + 1)
    viz.plot_fgs_curve(
        K_range,
        gap[:fgs_config['fcm']['max_clusters']],
        sk[:fgs_config['fcm']['max_clusters']],
        optimal_k=optimal_k,
        title="FGS Gap曲线",
        save_path='results/figures/fgs_curve.png'
    )
    
    # 绘制收敛曲线
    viz.plot_convergence_curve(
        fwpfcm.J_history,
        title="FWPFCM收敛曲线",
        save_path='results/figures/convergence_curve.png'
    )
    
    print("\n所有图表已保存到 results/figures/ 目录")
    
    # 7. 总结
    print("\n" + "=" * 80)
    print("实验总结")
    print("=" * 80)
    print(f"数据集: {loader.dataset_name}")
    print(f"最优聚类数 K: {optimal_k}")
    print(f"准确率: {accuracy:.4f}")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")
    print(f"ESC: {esc_mean:.4f}")
    print(f"未知类别检测: 发现 {unknown_info['n_unknown_clusters']} 个新类别")
    print("=" * 80)
    print("\n演示完成！")
    print("=" * 80)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n程序出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
