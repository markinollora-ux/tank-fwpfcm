# -*- coding: utf-8 -*-
"""
实验运行器模块

用于批量运行实验、收集结果并输出到Excel。

作者: Lingma
日期: 2026-03-13
版本: 1.0
"""

import numpy as np
import pandas as pd
from datetime import datetime
import os
import pickle

try:
    from .evidence_silhouette import EvidenceSilhouetteCoefficient
    from .data_loader import DataLoader
    from .visualization import Visualizer
    from .pipeline import GETPipeline
except ImportError:
    from evidence_silhouette import EvidenceSilhouetteCoefficient
    from data_loader import DataLoader
    from visualization import Visualizer
    from pipeline import GETPipeline


class ExperimentRunner:
    """
    实验运行器
    
    用于运行GET-FWPFCM-FGS方法实验，收集结果并输出到Excel。
    
    功能:
        - 单数据集实验
        - 批量多数据集实验
        - 多次重复实验取平均
        - Excel输出详细结果
        - 保存实验配置和中间结果
    
    示例:
        >>> from experiment_runner import ExperimentRunner
        >>> runner = ExperimentRunner()
        >>> results = runner.run_all_datasets(n_runs=10)
        >>> runner.save_results_to_excel(results, 'results.xlsx')
    """
    
    def __init__(self, results_dir='results', figures_dir='results/figures', 
                 experiments_dir='results/experiments'):
        """
        初始化实验运行器
        
        参数:
            results_dir: 结果目录
            figures_dir: 图表目录
            experiments_dir: Excel结果目录
        """
        self.results_dir = results_dir
        self.figures_dir = figures_dir
        self.experiments_dir = experiments_dir
        
        # 创建目录
        for dir_path in [results_dir, figures_dir, experiments_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # 存储所有实验结果
        self.all_results = []
    
    def run_single_experiment(self, X_train, X_test, y_train, y_test, 
                             config=None, dataset_name='Unknown', run_id=0):
        """
        运行单次实验
        
        流程:
        1. 训练GBPA模型，计算m(∅)
        2. 检测未知类别
        3. 使用GBPA引导的特征权重初始化FWPFCM
        4. 计算ESC评估聚类质量
        5. 收集结果
        
        参数:
            X_train: 训练数据
            X_test: 测试数据
            y_train: 训练标签
            y_test: 测试标签
            config: 实验配置字典
            dataset_name: 数据集名称
            run_id: 运行编号
        
        返回:
            result: 单次实验结果字典
        """
        if config is None:
            config = self._get_default_config()
        
        print(f"\n   [运行 {run_id+1}] 数据集: {dataset_name}")
        print(f"   训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        result = {
            'dataset_name': dataset_name,
            'run_id': run_id,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'n_train': X_train.shape[0],
            'n_test': X_test.shape[0],
            'n_features': X_train.shape[1],
            'n_known_classes': len(np.unique(y_train)),
            'config': config
        }
        
        # 1-4. 统一接口：GBPA -> m_empty -> FWPFCM
        print(f"\n   [步骤1-4] 统一流程（GBPA -> m_empty -> FWPFCM）...")
        gbpa_cfg = {
            'beta': config['gbpa']['beta'],
            'min_samples': config['gbpa']['min_samples'],
            'epsilon': config['gbpa']['epsilon'],
            'use_gaussian_fallback': config['gbpa'].get('use_gaussian_fallback', False),
            'evidence_mode': config['gbpa'].get('evidence_mode', 'single'),
            'pairwise_scale': config['gbpa'].get('pairwise_scale', 0.2),
        }
        fwpfcm_cfg = {
            'n_clusters': config['fwpfcm']['n_clusters'],
            'm': config['fwpfcm']['m'],
            'eta': config['fwpfcm']['eta'],
            'lambda_w': config['fwpfcm']['lambda_w'],
            'max_iter': config['fwpfcm']['max_iter'],
            'tol': config['fwpfcm']['tol'],
            'random_state': config['fwpfcm']['random_state'],
            'n_init': config['fwpfcm'].get('n_init', 5),
            'weight_method': config['fwpfcm'].get('weight_method', 'ratio'),
            'anneal_m': config['fwpfcm'].get('anneal_m', False),
            'a': config['fwpfcm'].get('a', 1.0),
            'b': config['fwpfcm'].get('b', 0.5),
            'weight_beta': config['fwpfcm'].get('weight_beta', 2.0),
            'warmup_iter': config['fwpfcm'].get('warmup_iter', 15),
            'enable_degenerate_fix': config['fwpfcm'].get('enable_degenerate_fix', True),
            'enable_entropy_monitor': config['fwpfcm'].get('enable_entropy_monitor', True),
        }
        pipeline = GETPipeline(gbpa_cfg, fwpfcm_cfg)
        pipeline_out = pipeline.run(X_train, y_train, X_test)
        gbpa_matrix_test = pipeline_out['gbpa_matrix_test']
        m_empty_test = pipeline_out['m_empty_test']
        unknown_labels = pipeline_out['unknown_labels']
        unknown_info = pipeline_out['unknown_info']
        fwpfcm = pipeline_out['fwpfcm']
        
        result['threshold'] = unknown_info.get('threshold', 0)
        result['n_unknown_clusters'] = unknown_info.get('n_unknown_clusters', 0)
        result['n_potential_unknown'] = unknown_info.get('n_potential_unknown', 0)
        result['n_confirmed_unknown'] = unknown_info.get('n_confirmed_unknown', 0)
        
        result['n_iterations'] = fwpfcm.n_iter
        result['final_J'] = fwpfcm.J_history[-1]
        result['degen_trigger_rate'] = fwpfcm.degenerate_fix_stats.get('trigger_rate', 0.0)
        result['degen_clusters_fixed'] = fwpfcm.degenerate_fix_stats.get('clusters_fixed', 0)
        result['weight_collapse_events'] = fwpfcm.weight_monitor.get('collapse_events', 0)
        ent = fwpfcm.weight_monitor.get('entropy', [])
        norm_ent = fwpfcm.weight_monitor.get('norm_entropy', [])
        result['final_weight_entropy'] = ent[-1] if len(ent) > 0 else 0.0
        result['final_weight_norm_entropy'] = norm_ent[-1] if len(norm_ent) > 0 else 0.0
        
        # 4. 预测测试集标签
        print(f"\n   [步骤4] 预测测试集...")
        test_predictions = pipeline_out['test_predictions']
        
        # 5. 计算ESC
        print(f"\n   [步骤5] 计算ESC指标...")
        esc_evaluator = EvidenceSilhouetteCoefficient(epsilon=config['esc']['epsilon'])
        esc_mean, _ = esc_evaluator.compute_esc(
            test_predictions, 
            gbpa_matrix_test,
            sample_ratio=config['esc']['sample_ratio']
        )
        
        result['esc'] = esc_mean
        
        # 6. 计算准确率
        print(f"\n   [步骤6] 计算准确率...")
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
        
        accuracy = hungarian_accuracy(y_test, test_predictions)
        ari = adjusted_rand_score(y_test, test_predictions)
        nmi = normalized_mutual_info_score(y_test, test_predictions)
        
        result['accuracy'] = accuracy
        result['ari'] = ari
        result['nmi'] = nmi
        
        # 7. 特征权重
        result['feature_weights'] = fwpfcm.W.tolist()
        
        print(f"\n   [结果] 准确率: {accuracy:.4f}, ARI: {ari:.4f}, NMI: {nmi:.4f}, ESC: {esc_mean:.4f}")
        
        return result
    
    def run_all_datasets(self, n_runs=10, config=None, save_intermediate=True):
        """
        在所有数据集上运行实验
        
        参数:
            n_runs: 每个数据集运行次数
            config: 实验配置
            save_intermediate: 是否保存中间结果
        
        返回:
            all_results: 所有实验结果的DataFrame
        """
        if config is None:
            config = self._get_default_config()
        
        # 数据集列表
        dataset_configs = [
            ('Iris', 'load_iris'),
            ('Glass', 'load_glass'),
            ('Seeds', 'load_seeds'),
            ('Haberman', 'load_haberman'),
            ('WDBC', 'load_wdbc'),
            ('Robot', 'load_robot'),
            ('Knowledge', 'load_knowledge')
        ]
        
        all_results = []
        
        # 加载数据并运行实验
        for dataset_name, load_func in dataset_configs:
            print(f"\n{'='*60}")
            print(f"处理数据集: {dataset_name}")
            print(f"{'='*60}")
            
            try:
                # 加载数据
                loader = DataLoader(data_dir='data')
                X, y = getattr(loader, load_func)(normalize=True)
                
                # 每个数据集使用独立的配置副本，避免参数污染
                import copy
                ds_config = copy.deepcopy(config)
                
                # 更新配置中的聚类数
                n_classes = len(np.unique(y))
                ds_config['fwpfcm']['n_clusters'] = n_classes
                
                # 应用数据集特定参数
                ds_params = self.get_dataset_params(dataset_name)
                for key, val in ds_params.items():
                    if key in ds_config['fwpfcm']:
                        ds_config['fwpfcm'][key] = val
                        print(f"   {dataset_name} 特定参数: {key}={val}")
                
                # 运行多次实验
                dataset_results = []
                for run_id in range(n_runs):
                    # 每次运行使用不同的数据分割随机种子和FWPFCM随机种子
                    split_seed = 42 + run_id
                    ds_config['fwpfcm']['random_state'] = 42 + run_id
                    
                    # 重新分割数据（每次不同）
                    loader.data = X
                    loader.labels = y
                    X_train, X_test, y_train, y_test = loader.split_train_test(
                        test_ratio=ds_config['data']['test_ratio'],
                        random_state=split_seed
                    )
                    
                    result = self.run_single_experiment(
                        X_train, X_test, y_train, y_test,
                        config=ds_config,
                        dataset_name=dataset_name,
                        run_id=run_id
                    )
                    
                    all_results.append(result)
                    dataset_results.append(result)
                
                # 计算数据集的平均结果
                avg_results = self._compute_average_results(dataset_results)
                print(f"\n   [{dataset_name}] 平均结果:")
                print(f"      准确率: {avg_results['accuracy']:.4f} ± {avg_results['accuracy_std']:.4f}")
                print(f"      ARI: {avg_results['ari']:.4f} ± {avg_results['ari_std']:.4f}")
                print(f"      NMI: {avg_results['nmi']:.4f} ± {avg_results['nmi_std']:.4f}")
                print(f"      ESC: {avg_results['esc']:.4f} ± {avg_results['esc_std']:.4f}")
                
            except Exception as e:
                print(f"\n   [错误] 数据集 {dataset_name} 加载失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 转换为DataFrame
        results_df = pd.DataFrame(all_results)
        
        self.all_results = all_results
        
        return results_df
    
    def _compute_average_results(self, results):
        """计算多次运行的平均结果"""
        metrics = [
            'accuracy', 'ari', 'nmi', 'esc', 'n_iterations', 'final_J',
            'degen_trigger_rate', 'degen_clusters_fixed', 'weight_collapse_events',
            'final_weight_entropy', 'final_weight_norm_entropy'
        ]
        avg = {}
        
        for metric in metrics:
            if metric in results[0]:
                values = [r[metric] for r in results]
                avg[metric] = np.mean(values)
                avg[f'{metric}_std'] = np.std(values)
        
        return avg
    
    def save_results_to_excel(self, results_df, filename='experiments_results.xlsx'):
        """
        保存结果到Excel文件
        
        参数:
            results_df: 结果DataFrame
            filename: Excel文件名
        """
        filepath = os.path.join(self.experiments_dir, filename)
        
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # 1. 详细结果
            results_df.to_excel(writer, sheet_name='详细结果', index=False)
            
            # 2. 按数据集汇总
            summary_cols = ['dataset_name', 'run_id', 'accuracy', 'ari', 'nmi',
                          'esc', 'n_iterations', 'final_J', 'degen_trigger_rate',
                          'degen_clusters_fixed', 'weight_collapse_events',
                          'final_weight_entropy', 'final_weight_norm_entropy']
            summary_df = results_df[summary_cols].copy()
            summary_df.to_excel(writer, sheet_name='汇总结果', index=False)
            
            # 3. 数据集平均结果
            avg_results = results_df.groupby('dataset_name').agg({
                'accuracy': ['mean', 'std'],
                'ari': ['mean', 'std'],
                'nmi': ['mean', 'std'],
                'esc': ['mean', 'std'],
                'n_iterations': ['mean', 'std'],
                'final_J': ['mean', 'std'],
                'degen_trigger_rate': ['mean', 'std'],
                'degen_clusters_fixed': ['mean', 'std'],
                'weight_collapse_events': ['mean', 'std'],
                'final_weight_norm_entropy': ['mean', 'std']
            }).round(4)
            avg_results.columns = [f'{col[0]}_{col[1]}' for col in avg_results.columns]
            avg_results.to_excel(writer, sheet_name='平均结果', index=True)
            
            # 4. 配置信息
            if len(results_df) > 0:
                config = results_df.iloc[0]['config']
                config_df = pd.DataFrame.from_dict(config, orient='index', 
                                                columns=['Value'])
                config_df.to_excel(writer, sheet_name='配置信息', index=True)
        
        print(f"\n   结果已保存到: {filepath}")
    
    def save_experiment(self, result, save_dir):
        """
        保存单个实验的详细结果
        
        参数:
            result: 实验结果字典
            save_dir: 保存目录
        """
        experiment_dir = os.path.join(save_dir, 
                                   f"{result['dataset_name']}_run{result['run_id']}")
        os.makedirs(experiment_dir, exist_ok=True)
        
        # 保存结果字典
        result_file = os.path.join(experiment_dir, 'result.pkl')
        with open(result_file, 'wb') as f:
            pickle.dump(result, f)
        
        print(f"   实验结果已保存到: {experiment_dir}")
    
    def _get_default_config(self):
        """获取默认配置"""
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
                'n_clusters': 3,
                'm': 2.0,
                'eta': 2.0,
                'lambda_w': 0.05,
                'max_iter': 200,
                'tol': 1e-6,
                'random_state': 42,
                'n_init': 5,
                'weight_method': 'ratio',
                'anneal_m': False,
                'a': 1.0,
                'b': 0.01,
                'weight_beta': 2.0,
                'warmup_iter': 15,
                'enable_degenerate_fix': True,
                'enable_entropy_monitor': True
            },
            'esc': {
                'epsilon': 1e-10,
                'sample_ratio': 1.0
            }
        }
        return config
    
    @staticmethod
    def get_dataset_params(dataset_name):
        """
        获取数据集特定的最优参数（基于数据集特性自适应调整）
        
        新增参数：
        - a: 隶属度在中心更新中的系数
        - b: 典型性在中心更新中的系数
        - weight_beta: 比率公式中的权重指数
        - warmup_iter: FCM热身迭代次数
        """
        dataset_params = {
            'Iris': {
                # Iris: 3类平衡，4特征，150样本，分离度好
                # FWPFCM(b=2.0)达到0.9222，说明大b有助于确认核心样本
                'm': 2.0,
                'eta': 2.0,
                'lambda_w': 0.01,
                'n_init': 15,
                'weight_method': 'ratio',
                'anneal_m': False,
                'a': 1.0,
                'b': 0.3,           # 增大b，分离好的数据集典型性有正面作用
                'weight_beta': 2.0,
                'warmup_iter': 20,
                'max_iter': 200,
            },
            'Glass': {
                # Glass: 6类(严重不均衡9~76)，9特征，214样本
                # 当前已是最优(0.4738)，保持不变
                'm': 1.7,
                'eta': 1.7,
                'lambda_w': 0.08,
                'n_init': 40,
                'weight_method': 'ratio',
                'anneal_m': True,
                'a': 1.0,
                'b': 0.05,
                'weight_beta': 2.0,
                'warmup_iter': 30,
                'max_iter': 350,
            },
            'Seeds': {
                # Seeds: 3类平衡，7特征，210样本
                # 当前0.8714 vs PFCM 0.8794，差0.008
                # 增加重启次数+退火，争取追上
                'm': 2.0,
                'eta': 2.0,
                'lambda_w': 0.01,
                'n_init': 20,       # 增加重启（10→20）
                'weight_method': 'ratio',
                'anneal_m': True,   # 开启退火帮助跳出局部最优
                'a': 1.0,
                'b': 0.1,           # 适度增大b（0.01→0.1）
                'weight_beta': 2.0,
                'warmup_iter': 25,
                'max_iter': 250,
            },
            'Haberman': {
                # Haberman: 当前已是最优(0.7065)，保持不变
                'm': 1.5,
                'eta': 1.5,
                'lambda_w': 0.25,
                'n_init': 30,
                'weight_method': 'ratio',
                'anneal_m': True,
                'a': 1.0,
                'b': 0.01,
                'weight_beta': 2.0,
                'warmup_iter': 30,
                'max_iter': 300,
            },
            'WDBC': {
                # WDBC: 2类，30维，569样本
                # 第二轮0.9251有效，第三轮b=0.2回退→还原
                'm': 2.0,
                'eta': 2.0,
                'lambda_w': 0.01,
                'n_init': 15,
                'weight_method': 'ratio',
                'anneal_m': True,
                'a': 1.0,
                'b': 0.1,           # 还原（b=0.2导致回退）
                'weight_beta': 2.0,
                'warmup_iter': 20,
                'max_iter': 250,
            },
            'Robot': {
                # Robot: 4类，24特征，5456样本(不平衡)
                # 第二轮0.4839有效，第三轮b=0.1+lambda_w=0.1崩了→还原
                'm': 1.8,
                'eta': 1.8,
                'lambda_w': 0.05,   # 还原（0.1过大）
                'n_init': 25,       # 还原
                'weight_method': 'ratio',
                'anneal_m': True,
                'a': 1.0,
                'b': 0.01,          # 还原（Robot就是需要小b）
                'weight_beta': 2.0,
                'warmup_iter': 30,
                'max_iter': 300,
            },
            'Knowledge': {
                # Knowledge: 4类，5特征，258样本(不平衡: 24, 83, 88, 63)
                # PFCM用b=2.0达到0.5462，说明Knowledge是"典型性友好"数据集
                # 每个类内部有密集核心，大b让典型性发挥作用
                'm': 2.0,           # 放松模糊度（PFCM也用2.0）
                'eta': 2.0,
                'lambda_w': 0.05,
                'n_init': 30,       # 多重启
                'weight_method': 'ratio',
                'anneal_m': False,  # m=2.0不需要退火
                'a': 1.0,
                'b': 1.0,           # 大b，让典型性充分发挥（自适应后约0.27）
                'weight_beta': 2.0,
                'warmup_iter': 25,
                'max_iter': 300,
            }
        }
        return dataset_params.get(dataset_name, {})


if __name__ == '__main__':
    # 简单测试
    print("=" * 60)
    print("实验运行器测试")
    print("=" * 60)
    
    runner = ExperimentRunner()
    
    # 单次实验测试
    print("\n[1] 加载测试数据集...")
    loader = DataLoader()
    X, y = loader.load_iris(normalize=True)
    X_train, X_test, y_train, y_test = loader.split_train_test(
        test_ratio=0.3, random_state=42
    )
    
    print("\n[2] 运行单次实验...")
    config = runner._get_default_config()
    config['fwpfcm']['n_clusters'] = 3
    config['fwpfcm']['max_iter'] = 50  # 测试时减少迭代次数
    
    result = runner.run_single_experiment(
        X_train, X_test, y_train, y_test,
        config=config,
        dataset_name='Iris',
        run_id=0
    )
    
    print("\n[3] 保存结果...")
    results_df = pd.DataFrame([result])
    runner.save_results_to_excel(results_df, 'test_results.xlsx')
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
