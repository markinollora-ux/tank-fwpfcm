# -*- coding: utf-8 -*-
"""
模糊间隙统计模块 (FGS - Fuzzy Gap Statistic)

本模块实现了技术方案中用于确定最优聚类数K的FGS算法。

作者: Lingma
日期: 2026-03-13
版本: 1.0

核心功能:
    1. 使用模糊间隙统计确定最优聚类数 K
    2. 蒙特卡洛模拟生成参考分布
    3. 自动选择最佳 K 值

算法说明:
    FGS 是 Gap Statistic 的模糊版本，通过比较实际数据和参考分布的
    聚类效果来自动确定最优聚类数。
    
    核心思想:
    - 计算实际数据的 log(J_K) (K 个簇的目标函数值)
    - 通过蒙特卡洛模拟生成 B 个参考数据集
    - 计算参考数据集的 log(J*_K)
    - 计算 Gap(K) = E[log(J*_K)] - log(J_K)
    - 选择 Gap(K) >= Gap(K+1) - s_{K+1} 的最小 K

参考文献:
    - Tibshirani et al. (2001): Estimating the number of clusters in a data set
    - Fuzzy Gap Statistic 变体
"""

import numpy as np


class FGS:
    """
    模糊间隙统计（Fuzzy Gap Statistic）
    
    该类实现了 FGS 算法，通过比较实际数据和参考分布的聚类效果
    来自动确定最优聚类数 K。
    
    参数:
        config (dict): 配置字典，包含:
            - fcm: FCM 配置
                * max_clusters: 最大聚类数 K_max
                * m_exponent: 模糊指数 m
            - fgs: FGS 配置
                * B_monte_carlo: 蒙特卡洛模拟次数 B
    
    属性:
        optimal_k (int): 最优聚类数
        gap_values (ndarray): Gap 值数组，形状 (K_max,)
        sk_values (ndarray): 标准误数组，形状 (K_max,)
    
    示例:
        >>> from fgs import FGS
        >>> config = {'fcm': {'max_clusters': 10, 'm_exponent': 2.0}, 
        ...            'fgs': {'B_monte_carlo': 10}}
        >>> fgs = FGS(config)
        >>> optimal_k, gap, sk = fgs.run_fgs(data)
        >>> print(f"最优聚类数: {optimal_k}")
    """
    
    def __init__(self, config):
        """
        初始化 FGS 对象
        
        参数:
            config: 配置字典
        """
        self.config = config
        
        # 结果
        self.optimal_k = None
        self.gap_values = None
        self.sk_values = None
    
    def run_fgs(self, data):
        """
        执行 FGS 流程确定最佳 K
        
        步骤:
        1. 计算原始数据的 log(J_K) for K = 1, ..., K_max
        2. 蒙特卡洛模拟: 生成 B 个均匀分布的参考数据集
        3. 对每个参考数据集计算 log(J*_K)
        4. 计算 Gap(K) = E[log(J*_K)] - log(J_K)
        5. 计算标准误 s_K = sd_K * sqrt(1 + 1/B)
        6. 根据 Tibshirani 准则选择最优 K
        
        参数:
            data (ndarray): 输入数据，形状 (N, D)
        
        返回:
            optimal_k (int): 最优聚类数 K
            gap_values (ndarray): Gap 值数组
            sk_values (ndarray): 标准误数组
        """
        K_max = self.config['fcm']['max_clusters']
        B = self.config['fgs']['B_monte_carlo']
        m = self.config['fcm']['m_exponent']
        
        N, D = data.shape
        log_J = np.zeros(K_max)
        log_J_star = np.zeros((K_max, B))
        
        print("   > Starting FGS calculation...")
        
        # 1. 计算原始数据的 log(J)
        print("   > Processing Original Data: ", end='', flush=True)
        for k in range(1, K_max + 1):
            # 使用内部 FCM 算法
            _, _, J_val = self._fcm(data, k, m, 100, 1e-5)
            log_J[k-1] = np.log(max(J_val, 1e-10))
            if k % 5 == 0: print('.', end='', flush=True)
        print(" Done.")
        
        # 2. 蒙特卡洛模拟
        print(f"   > Running Monte Carlo (B={B}): ", end='', flush=True)
        min_v = np.min(data, axis=0)  # 数据最小值
        max_v = np.max(data, axis=0)  # 数据最大值
        
        for b in range(B):
            # 生成均匀分布的随机数据（参考分布）
            rand_data = min_v + (max_v - min_v) * np.random.rand(N, D)
            
            for k in range(1, K_max + 1):
                _, _, J_val_b = self._fcm(rand_data, k, m, 100, 1e-5)
                log_J_star[k-1, b] = np.log(max(J_val_b, 1e-10))
            
            if (b + 1) % 10 == 0: 
                print(f"{int((b+1)/B*100)}%...", end='', flush=True)
        print(" Done.")
        
        # 3. 计算统计量 (公式 15-17)
        mean_log_J_star = np.mean(log_J_star, axis=1)  # E[log(J*)]
        gap = mean_log_J_star - log_J                  # Gap(K) = E[log(J*)] - log(J)
        sd_k = np.sqrt(np.mean((log_J_star - mean_log_J_star[:, None])**2, axis=1))
        sk = sd_k * np.sqrt(1 + 1/B)                 # s_K = sd_K * sqrt(1 + 1/B)
        
        # 4. 寻找最佳 K (Tibshirani 准则，公式 18)
        # 选择满足 Gap(K) >= Gap(K+1) - s_{K+1} 的最小 K
        optimal_k = 1
        for k_idx in range(K_max - 1):
            if gap[k_idx] >= gap[k_idx+1] - sk[k_idx+1]:
                optimal_k = k_idx + 1
                break
        
        # 备选策略：如果没找到，找峰值
        if optimal_k == 1 and len(gap) > 1 and gap[0] < gap[1]:
            optimal_k = np.argmax(gap) + 1
        
        self.optimal_k = optimal_k
        self.gap_values = gap
        self.sk_values = sk
        
        print(f"   > Optimal K: {optimal_k}")
        
        return optimal_k, gap, sk
    
    def _fcm(self, data, cluster_n, m, max_iter, min_improv):
        """
        手写 FCM 算法（带 K-Means++ 风格的初始化）
        
        参数:
            data (ndarray): 输入数据，形状 (N, D)
            cluster_n (int): 聚类数目
            m (float): 模糊指数
            max_iter (int): 最大迭代次数
            min_improv (float): 收敛阈值
        
        返回:
            centers (ndarray): 聚类中心，形状 (cluster_n, D)
            U (ndarray): 隶属度矩阵，形状 (cluster_n, N)
            J_final (float): 最终目标函数值
        """
        N, D = data.shape
        
        # 特殊情况：只有1个簇
        if cluster_n == 1:
            center = np.mean(data, axis=0)
            dists = np.sum((data - center)**2, axis=1)
            J_final = np.sum(dists)
            return np.array([center]), np.ones((1, N)), J_final

        # 从数据中随机选择初始中心，避免随机隶属度导致的 NaN
        rand_indices = np.random.choice(N, cluster_n, replace=False)
        centers = data[rand_indices, :]
        
        # 初始化隶属度
        U = np.zeros((cluster_n, N))
        
        # 预计算距离以初始化 U
        dists = np.zeros((cluster_n, N))
        for c in range(cluster_n):
            dists[c, :] = np.sum((data - centers[c, :])**2, axis=1)
        
        dists[dists < 1e-10] = 1e-10
        inv_dists = dists ** (-1 / (m - 1))
        sum_inv = np.sum(inv_dists, axis=0)
        U = inv_dists / (sum_inv + 1e-10)
        
        J_old = float('inf')
        J_final = 0
        
        # 迭代优化
        for i in range(max_iter):
            # 1. 更新中心 (公式 14 的变体)
            Um = U ** m
            sum_Um = np.sum(Um, axis=1)
            sum_Um[sum_Um == 0] = 1e-10  # 保护
            
            centers = (Um @ data) / sum_Um[:, None]
            
            # 2. 计算距离
            dists = np.zeros((cluster_n, N))
            for c in range(cluster_n):
                dists[c, :] = np.sum((data - centers[c, :])**2, axis=1)
            
            # 3. 计算目标函数
            J_final = np.sum(Um * dists)
            
            # NaN 检查
            if np.isnan(J_final):
                J_final = J_old
                break
            
            # 收敛检查
            if abs(J_final - J_old) < min_improv:
                break
            J_old = J_final
            
            # 4. 更新隶属度
            dists[dists < 1e-10] = 1e-10
            inv_dists = dists ** (-1 / (m - 1))
            sum_inv = np.sum(inv_dists, axis=0)
            U = inv_dists / (sum_inv + 1e-10)
        
        return centers, U, J_final


if __name__ == '__main__':
    # 简单测试
    from sklearn.datasets import make_blobs
    
    print("=" * 60)
    print("FGS 模块测试")
    print("=" * 60)
    
    # 生成测试数据（4个簇）
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=2, 
                           cluster_std=0.8, random_state=42)
    
    # 配置
    config = {
        'fcm': {'max_clusters': 10, 'm_exponent': 2.0},
        'fgs': {'B_monte_carlo': 5}  # 测试时使用较小的 B
    }
    
    # 运行 FGS
    print("\n[1] 运行 FGS...")
    fgs = FGS(config)
    optimal_k, gap, sk = fgs.run_fgs(X)
    
    print(f"\n[2] 结果:")
    print(f"   最优聚类数 K: {optimal_k}")
    print(f"   Gap 值: {gap}")
    print(f"   标准误: {sk}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
