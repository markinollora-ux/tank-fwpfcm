# -*- coding: utf-8 -*-
"""
批量实验脚本

在所有数据集上运行多次实验，并生成Excel结果报告。

作者: Lingma
日期: 2026-03-13
版本: 1.0
"""

import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from experiment_runner import ExperimentRunner


def main():
    """主函数"""
    
    print("=" * 80)
    print("GET-FWPFCM-FGS: 批量实验脚本")
    print("=" * 80)
    
    # 创建实验运行器
    runner = ExperimentRunner(
        results_dir='results',
        figures_dir='results/figures',
        experiments_dir='results/experiments'
    )
    
    # 实验配置
    config = {
        'data': {
            'test_ratio': 0.3,
            'random_state': 42,
            'normalize': True
        },
        'gbpa': {
            'beta': 1.5,
            'min_samples': 5,
            'epsilon': 1e-10,
            'use_gaussian_fallback': False,
            'evidence_mode': 'single',
            'pairwise_scale': 0.2
        },
        'fwpfcm': {
            'n_clusters': 3,  # 会根据数据集自动调整
            'm': 2.0,         # 会被数据集特定参数覆盖
            'eta': 2.0,       # 会被数据集特定参数覆盖
            'lambda_w': 0.05, # 会被数据集特定参数覆盖
            'max_iter': 200,
            'tol': 1e-6,
            'random_state': 42,
            'n_init': 5,       # 多次重启取最优
            'weight_method': 'ratio',   # 使用更稳定的比率公式
            'anneal_m': False,  # 会被数据集特定参数覆盖
            'a': 1.0,          # 隶属度系数
            'b': 0.5,          # 典型性系数
            'weight_beta': 2.0, # 权重指数
            'warmup_iter': 15,   # FCM热身迭代次数
            'enable_degenerate_fix': True,
            'enable_entropy_monitor': True
        },
        'esc': {
            'epsilon': 1e-10,
            'sample_ratio': 1.0  # 使用所有样本计算ESC
        }
    }
    
    # 运行参数
    n_runs = 10  # 每个数据集运行10次
    
    print("\n实验配置:")
    print(f"   每个数据集运行次数: {n_runs}")
    print(f"   训练集/测试集比例: {1-config['data']['test_ratio']}/{config['data']['test_ratio']}")
    print(f"   GBPA beta: {config['gbpa']['beta']}")
    print(f"   FWPFCM m: {config['fwpfcm']['m']}")
    print(f"   FWPFCM lambda_w: {config['fwpfcm']['lambda_w']}")
    print(f"   FWPFCM weight_method: {config['fwpfcm']['weight_method']}")
    print(f"   FWPFCM a/b: {config['fwpfcm']['a']}/{config['fwpfcm']['b']}")
    print(f"   FWPFCM warmup_iter: {config['fwpfcm']['warmup_iter']}")
    
    # 运行实验
    print("\n开始批量实验...")
    print("=" * 80)
    
    results_df = runner.run_all_datasets(
        n_runs=n_runs,
        config=config,
        save_intermediate=True
    )
    
    # 保存结果到Excel
    print("\n" + "=" * 80)
    print("保存实验结果")
    print("=" * 80)
    
    timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    excel_filename = f'experiments_results_{timestamp}.xlsx'
    
    runner.save_results_to_excel(results_df, excel_filename)
    
    # 打印汇总
    print("\n" + "=" * 80)
    print("实验结果汇总")
    print("=" * 80)
    
    # 按数据集汇总
    summary = results_df.groupby('dataset_name').agg({
        'accuracy': ['mean', 'std'],
        'ari': ['mean', 'std'],
        'nmi': ['mean', 'std'],
        'esc': ['mean', 'std']
    }).round(4)
    
    print("\n各数据集平均性能:")
    print(f"\n{'数据集':<12} {'准确率':<15} {'ARI':<15} {'NMI':<15} {'ESC':<15}")
    print("-" * 80)
    
    for dataset_name in summary.index:
        acc_mean = summary.loc[dataset_name, ('accuracy', 'mean')]
        acc_std = summary.loc[dataset_name, ('accuracy', 'std')]
        ari_mean = summary.loc[dataset_name, ('ari', 'mean')]
        ari_std = summary.loc[dataset_name, ('ari', 'std')]
        nmi_mean = summary.loc[dataset_name, ('nmi', 'mean')]
        nmi_std = summary.loc[dataset_name, ('nmi', 'std')]
        esc_mean = summary.loc[dataset_name, ('esc', 'mean')]
        esc_std = summary.loc[dataset_name, ('esc', 'std')]
        
        print(f"{dataset_name:<12} {acc_mean:.4f}±{acc_std:.4f}   "
              f"{ari_mean:.4f}±{ari_std:.4f}   "
              f"{nmi_mean:.4f}±{nmi_std:.4f}   "
              f"{esc_mean:.4f}±{esc_std:.4f}")
    
    print("=" * 80)
    print(f"\n所有实验结果已保存到: results/experiments/{excel_filename}")
    print("实验完成！")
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
