# -*- coding: utf-8 -*-
"""
证据轮廓系数（Evidence Silhouette Coefficient, ESC）评估模块

本模块实现了技术方案中的创新点3：结合证据距离的聚类有效性指标。

作者: Lingma
日期: 2026-03-13
版本: 1.0

核心功能:
    1. 计算证据轮廓系数 (ESC)
    2. 结合证据距离和几何相似度
    3. 评估聚类质量

算法说明:
    ESC 是对传统轮廓系数的改进，它不仅考虑几何距离，
    还考虑了证据理论中的证据一致性。
    
    对于样本 i:
    - a(i): 与同簇其他样本的平均证据相似度
    - b(i): 与最近异簇的平均证据相似度
    - ESC(i) = (b(i) - a(i)) / max(a(i), b(i))
    
    证据相似度 S(i,j) = (1 - d_e(m_i, m_j)) × IoU(m_i, m_j)
    
    其中:
    - d_e: Jousselme 证据距离
    - IoU: 焦元交集度量

参考文献:
    - Traditional Silhouette Coefficient
    - Jousselme Distance
    - Evidence Theory
"""

import numpy as np
from scipy.spatial.distance import cdist


class EvidenceSilhouetteCoefficient:
    """
    证据轮廓系数评估器
    
    该类实现了结合证据距离的聚类有效性指标（ESC）。
    
    传统轮廓系数仅考虑几何距离，ESC 进一步考虑证据一致性，
    使得评估更适合开放世界聚类场景。
    
    参数:
        epsilon (float): 数值稳定性参数，默认 1e-10
    
    属性:
        results (dict): 存储评估结果
    
    示例:
        >>> from evidence_silhouette import EvidenceSilhouetteCoefficient
        >>> evaluator = EvidenceSilhouetteCoefficient()
        >>> esc_mean, esc_per_sample = evaluator.compute_esc(labels, gbpa_matrix)
        >>> print(f"ESC: {esc_mean:.4f}")
    """
    
    def __init__(self, epsilon=1e-10):
        """
        初始化评估器
        
        参数:
            epsilon: 数值稳定性参数
        """
        self.epsilon = epsilon
        self.results = {}
    
    def compute_evidence_similarity(self, m_i, m_j):
        """
        计算两个样本的证据相似度
        
        证据相似度公式:
            S(i,j) = (1 - d_e(m_i, m_j)) × IoU(m_i, m_j)
        
        其中:
            - d_e: Jousselme 证据距离
            - IoU: 焦元交集度量（交并比）
        
        参数:
            m_i (ndarray): 样本 i 的 BPA 向量
            m_j (ndarray): 样本 j 的 BPA 向量
        
        返回:
            similarity (float): 证据相似度，范围 [0, 1]
        
        说明:
            - Jousselme 距离 d_e 衡量两个 BPA 之间的差异
            - IoU 衡量两个 BPA 焦元的重叠程度
            - 两者结合得到更全面的证据相似度
        """
        m_i = np.array(m_i).flatten()
        m_j = np.array(m_j).flatten()
        
        # 确保长度一致
        n = min(len(m_i), len(m_j))
        m_i = m_i[:n]
        m_j = m_j[:n]
        
        # 计算 Jousselme 距离
        diff = m_i - m_j
        D = np.eye(n)  # 简化：假设都是单元素焦元
        d_e = np.sqrt(0.5 * diff @ D @ diff)
        d_e = np.clip(d_e, 0, 1)
        
        # 计算 IoU（简化版本）
        # 找出非零焦元
        focal_i = set(np.where(m_i > self.epsilon)[0])
        focal_j = set(np.where(m_j > self.epsilon)[0])
        
        if len(focal_i) == 0 or len(focal_j) == 0:
            iou = 0
        else:
            intersection = len(focal_i & focal_j)
            union = len(focal_i | focal_j)
            iou = intersection / union if union > 0 else 0
        
        # 证据相似度
        similarity = (1 - d_e) * iou
        
        return similarity
    
    def compute_esc_for_sample(self, i, labels, gbpa_matrix, distances=None):
        """
        计算单个样本的 ESC
        
        参数:
            i (int): 样本索引
            labels (ndarray): 聚类标签，形状 (n_samples,)
            gbpa_matrix (ndarray): GBPA 矩阵，形状 (n_samples, n_classes+1)
            distances (ndarray, optional): 预计算的几何距离矩阵
        
        返回:
            esc_i (float): 样本 i 的 ESC 值
        
        算法说明:
            1. 计算同簇样本的平均证据相似度 a(i)
            2. 计算到最近异簇的平均证据相似度 b(i)
            3. ESC(i) = (b(i) - a(i)) / max(a(i), b(i))
        """
        n_samples = len(labels)
        label_i = labels[i]
        
        # 同簇样本索引（排除自己）
        same_cluster_mask = (labels == label_i)
        same_cluster_mask[i] = False  # 排除自己
        
        n_same = np.sum(same_cluster_mask)
        
        # 检查是否有足够的同簇样本和异簇标签
        unique_labels = np.unique(labels)
        other_labels = unique_labels[unique_labels != label_i]
        
        if n_same == 0 or len(other_labels) == 0:
            return 0
        
        # 计算到同簇样本的平均证据相似度
        sum_sim_same = 0
        for j in np.where(same_cluster_mask)[0]:
            sim = self.compute_evidence_similarity(gbpa_matrix[i, :], gbpa_matrix[j, :])
            sum_sim_same += sim
        a_i = sum_sim_same / n_same
        
        # 计算到最近异簇的最小平均证据相似度
        b_i = np.inf
        for other_label in other_labels:
            other_mask = (labels == other_label)
            n_other_cluster = np.sum(other_mask)
            
            if n_other_cluster == 0:
                continue
            
            sum_sim_other = 0
            for j in np.where(other_mask)[0]:
                sim = self.compute_evidence_similarity(gbpa_matrix[i, :], gbpa_matrix[j, :])
                sum_sim_other += sim
            
            avg_sim_other = sum_sim_other / n_other_cluster
            
            # 转换为"距离"形式（1 - 相似度）
            dist_other = 1 - avg_sim_other
            
            if dist_other < b_i:
                b_i = dist_other
        
        # 转换 a_i 为距离形式
        a_i = 1 - a_i
        
        # 计算 ESC
        if max(a_i, b_i) < self.epsilon:
            esc_i = 0
        else:
            esc_i = (b_i - a_i) / max(a_i, b_i)
        
        return esc_i
    
    def compute_esc(self, labels, gbpa_matrix, distances=None, sample_ratio=1.0):
        """
        计算整体 ESC 指标
        
        参数:
            labels (ndarray): 聚类标签，形状 (n_samples,)
            gbpa_matrix (ndarray): GBPA 矩阵，形状 (n_samples, n_classes+1)
            distances (ndarray, optional): 预计算的几何距离矩阵
            sample_ratio (float): 采样比例（用于加速大数据集）
        
        返回:
            esc_mean (float): 平均 ESC
            esc_per_sample (ndarray): 每个样本的 ESC
        
        说明:
            对于大数据集，可以使用采样策略减少计算时间。
            sample_ratio=1.0 表示使用所有样本。
        """
        n_samples = len(labels)
        
        # 如果样本太多，使用采样
        if sample_ratio < 1.0:
            n_sampled = int(n_samples * sample_ratio)
            sampled_indices = np.random.choice(n_samples, n_sampled, replace=False)
        else:
            sampled_indices = np.arange(n_samples)
        
        esc_per_sample = np.zeros(n_samples)
        
        print(f"   计算 ESC 指标...")
        
        for idx, i in enumerate(sampled_indices):
            esc_per_sample[i] = self.compute_esc_for_sample(
                i, labels, gbpa_matrix, distances
            )
            
            if (idx + 1) % 50 == 0:
                print(f"   进度：{idx + 1}/{len(sampled_indices)}")
        
        # 对于未采样的样本，使用平均值填充
        if sample_ratio < 1.0:
            unsampled_mask = np.ones(n_samples, dtype=bool)
            unsampled_mask[sampled_indices] = False
            esc_per_sample[unsampled_mask] = np.mean(esc_per_sample[sampled_indices])
        
        esc_mean = np.mean(esc_per_sample)
        
        self.results = {
            'esc_mean': esc_mean,
            'esc_per_sample': esc_per_sample,
            'esc_std': np.std(esc_per_sample),
            'esc_min': np.min(esc_per_sample),
            'esc_max': np.max(esc_per_sample)
        }
        
        print(f"   ESC 均值：{esc_mean:.4f} ± {self.results['esc_std']:.4f}")
        
        return esc_mean, esc_per_sample
    
    def compute_traditional_silhouette(self, X, labels):
        """
        计算传统轮廓系数（用于对比）
        
        参数:
            X (ndarray): 原始数据，形状 (n_samples, n_features)
            labels (ndarray): 聚类标签，形状 (n_samples,)
        
        返回:
            silhouette_mean (float): 平均轮廓系数
        """
        from sklearn.metrics import silhouette_score
        
        silhouette_mean = silhouette_score(X, labels, metric='euclidean')
        
        print(f"   传统轮廓系数：{silhouette_mean:.4f}")
        
        return silhouette_mean
    
    def compare_esc_vs_silhouette(self, X, labels, gbpa_matrix):
        """
        比较 ESC 和传统轮廓系数
        
        参数:
            X (ndarray): 原始数据
            labels (ndarray): 聚类标签
            gbpa_matrix (ndarray): GBPA 矩阵
        
        返回:
            comparison (dict): 对比结果字典
        """
        esc_mean, _ = self.compute_esc(labels, gbpa_matrix)
        sil_mean = self.compute_traditional_silhouette(X, labels)
        
        comparison = {
            'esc': esc_mean,
            'silhouette': sil_mean,
            'difference': esc_mean - sil_mean,
            'relative_diff': (esc_mean - sil_mean) / (abs(sil_mean) + self.epsilon)
        }
        
        print(f"\n对比结果:")
        print(f"   ESC: {esc_mean:.4f}")
        print(f"   Silhouette: {sil_mean:.4f}")
        print(f"   差异：{comparison['difference']:.4f}")
        
        return comparison
    
    def evaluate_clustering_quality(self, X, labels, gbpa_matrix):
        """
        综合评估聚类质量
        
        结合多个指标进行综合评估:
        - ESC: 证据轮廓系数
        - Silhouette: 传统轮廓系数
        - 簇内紧密度: 平均簇内距离
        - 簇间分离度: 平均簇间距离
        - 质量评分: 综合指标
        
        参数:
            X (ndarray): 原始数据
            labels (ndarray): 聚类标签
            gbpa_matrix (ndarray): GBPA 矩阵
        
        返回:
            evaluation (dict): 综合评估结果
        """
        # 计算各项指标
        esc_mean, esc_per_sample = self.compute_esc(labels, gbpa_matrix)
        sil_mean = self.compute_traditional_silhouette(X, labels)
        
        # 计算簇内紧密度
        unique_labels = np.unique(labels)
        intra_cluster_dist = []
        
        for label in unique_labels:
            cluster_mask = (labels == label)
            cluster_data = X[cluster_mask]
            
            if len(cluster_data) > 1:
                # 计算簇内平均距离
                dist_matrix = cdist(cluster_data, cluster_data)
                avg_dist = np.mean(dist_matrix[np.triu_indices(len(dist_matrix), k=1)])
                intra_cluster_dist.append(avg_dist)
        
        avg_intra_dist = np.mean(intra_cluster_dist)
        
        # 计算簇间分离度
        inter_cluster_dist = []
        centroids = []
        
        for label in unique_labels:
            cluster_mask = (labels == label)
            centroid = np.mean(X[cluster_mask], axis=0)
            centroids.append(centroid)
        
        centroids = np.array(centroids)
        dist_matrix = cdist(centroids, centroids)
        inter_cluster_dist = dist_matrix[np.triu_indices(len(centroids), k=1)]
        avg_inter_dist = np.mean(inter_cluster_dist)
        
        # 综合评分: (ESC + Silhouette) / 2 × (簇间距离 / 簇内距离)
        quality_score = (esc_mean + sil_mean) / 2 * (avg_inter_dist / (avg_intra_dist + 1e-10))
        
        evaluation = {
            'esc': esc_mean,
            'silhouette': sil_mean,
            'intra_cluster_distance': avg_intra_dist,
            'inter_cluster_distance': avg_inter_dist,
            'quality_score': quality_score,
            'n_clusters': len(unique_labels),
            'n_samples': len(labels),
            'cluster_sizes': [np.sum(labels == l) for l in unique_labels]
        }
        
        print(f"\n综合聚类质量评估:")
        print(f"   簇数：{len(unique_labels)}")
        print(f"   样本数：{len(labels)}")
        print(f"   各簇大小：{evaluation['cluster_sizes']}")
        print(f"   ESC: {esc_mean:.4f}")
        print(f"   Silhouette: {sil_mean:.4f}")
        print(f"   簇内距离：{avg_intra_dist:.4f}")
        print(f"   簇间距离：{avg_inter_dist:.4f}")
        print(f"   质量评分：{quality_score:.4f}")
        
        return evaluation


if __name__ == '__main__':
    # 简单测试
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans
    
    print("=" * 60)
    print("证据轮廓系数测试")
    print("=" * 60)
    
    # 生成测试数据
    X, y_true = make_blobs(n_samples=200, centers=4, n_features=2, 
                           cluster_std=0.8, random_state=42)
    
    # 使用 K-means 聚类
    kmeans = KMeans(n_clusters=4, random_state=42)
    labels = kmeans.fit_predict(X)
    
    # 模拟 GBPA 矩阵（简化：使用 one-hot 编码）
    n_samples = X.shape[0]
    n_clusters = 4
    gbpa_matrix = np.zeros((n_samples, n_clusters + 1))
    
    for i in range(n_samples):
        gbpa_matrix[i, labels[i]] = 0.9  # 高置信度
        gbpa_matrix[i, -1] = 0.1  # 少量未知质量
    
    # 计算 ESC
    esc_evaluator = EvidenceSilhouetteCoefficient()
    
    print("=" * 60)
    print("证据轮廓系数测试")
    print("=" * 60)
    
    evaluation = esc_evaluator.evaluate_clustering_quality(X, labels, gbpa_matrix)
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
