# -*- coding: utf-8 -*-
"""
增强的广义基本概率指派模块 (Enhanced GBPA)

本模块实现了技术方案中的创新点1和创新点2：
- 创新点1: GBPA引导的特征权重初始化
- 创新点2: 基于m(∅)动态阈值的未知类别发现

作者: Lingma
日期: 2026-03-13
版本: 1.0

核心功能:
    1. 计算 GBPA（广义基本概率指派）
    2. 动态阈值确定未知类别
    3. 基于密度的未知类别确认

参考文献:
    - 广义证据理论 (GET)
    - 三角形隶属度函数
    - DBSCAN密度聚类
"""

import numpy as np
from scipy.spatial.distance import cdist


class EnhancedGBPA:
    """
    增强的 GBPA 计算与未知类别发现
    
    该类实现了基于广义证据理论的未知类别检测方法。
    通过计算每个样本对各已知类别的隶属度（GBPA），
    并将剩余质量分配给空集 m(∅)，从而识别潜在未知样本。
    
    参数:
        beta (float): 动态阈值参数，默认 1.5
            - 控制未知类别检测的敏感度
            - 1.5 符合箱线图异常值标准（Q3 + 1.5*IQR）
            - 值越大，检测越严格（ fewer unknown samples）
        
        min_samples (int): 确认新类别的最小样本数，默认 5
            - 用于DBSCAN密度聚类
            - 防止噪声被误判为新类别
        
        epsilon (float): 数值稳定性参数，默认 1e-10
            - 防止除零错误
    
    属性:
        models (dict): 训练得到的各类别模型参数
            - 每个类别包含: min, mean, max, std, centroid
        threshold (float): 动态阈值 τ = Q3 + β × IQR
        gbpa_matrix (ndarray): GBPA矩阵 (n_samples, n_classes + 1)
        m_empty (ndarray): 空集质量 m(∅) 数组
        unknown_labels (ndarray): 未知类别标签
    
    示例:
        >>> from enhanced_gbpa import EnhancedGBPA
        >>> gbpa = EnhancedGBPA(beta=1.5, min_samples=5)
        >>> gbpa.train_models(X_train, y_train)
        >>> gbpa_matrix, m_empty = gbpa.calculate_gbpa(X_test)
        >>> unknown_labels, info = gbpa.detect_unknown_classes(X_test)
    """
    
    def __init__(
        self,
        beta=1.5,
        min_samples=5,
        epsilon=1e-10,
        use_gaussian_fallback=False,
        evidence_mode='single',
        pairwise_scale=0.2
    ):
        """
        初始化 EnhancedGBPA 对象
        
        参数:
            beta: 动态阈值参数
            min_samples: 确认新类别的最小样本数
            epsilon: 数值稳定性参数
            use_gaussian_fallback: 是否启用高斯后备（默认 False）
            evidence_mode: 证据建模模式，'single' 或 'pairwise'
            pairwise_scale: pairwise 模式下的多子集质量缩放系数
        """
        self.beta = beta
        self.min_samples = min_samples
        self.epsilon = epsilon
        self.use_gaussian_fallback = use_gaussian_fallback
        self.evidence_mode = evidence_mode
        self.pairwise_scale = pairwise_scale
        if self.evidence_mode not in ('single', 'pairwise'):
            raise ValueError("evidence_mode 必须是 'single' 或 'pairwise'")
        
        # 训练得到的模型参数
        # 格式: {类别标签: {'min': ..., 'mean': ..., 'max': ..., 'std': ..., 'centroid': ...}}
        self.models = {}
        
        # 动态阈值，由 compute_dynamic_threshold() 计算
        self.threshold = None
        
        # 计算结果
        self.gbpa_matrix = None  # GBPA矩阵
        self.m_empty = None      # 空集质量 m(∅)
        self.unknown_labels = None  # 未知类别标签
    
    def train_models(self, X_train, y_train):
        """
        训练已知类别的表示模型
        
        为每个已知类别计算统计参数，用于后续的隶属度计算。
        这些参数定义了三角形隶属度函数的形状。
        
        参数:
            X_train (ndarray): 训练数据，形状 (n_samples, n_features)
            y_train (ndarray): 训练标签，形状 (n_samples,)
        
        返回:
            self: 返回自身，支持链式调用
        
        说明:
            对每个类别，计算以下统计量:
            - min: 每个特征的最小值
            - mean: 每个特征的均值（三角形顶点）
            - max: 每个特征的最大值
            - std: 每个特征的标准差
            - centroid: 类别中心（所有特征的均值向量）
        """
        classes = np.unique(y_train)
        
        for cls in classes:
            # 提取该类别的数据
            cls_data = X_train[y_train == cls]
            
            cls_std = np.std(cls_data, axis=0) + self.epsilon
            cls_min = np.min(cls_data, axis=0)
            cls_max = np.max(cls_data, axis=0)
            cls_mean = np.mean(cls_data, axis=0)
            
            # 扩展边界：min - 1*std, max + 1*std，避免边界/标准化后的样本隶属度为0
            extended_min = cls_min - 1.0 * cls_std
            extended_max = cls_max + 1.0 * cls_std
            
            # 存储该类别的统计参数
            self.models[cls] = {
                'min': extended_min,               # 扩展后的最小值
                'mean': cls_mean,                  # 均值（三角形顶点）
                'max': extended_max,               # 扩展后的最大值
                'std': cls_std,                    # 标准差
                'centroid': cls_mean               # 类别中心
            }
        
        print(f"   已训练 {len(classes)} 个类别的 GBPA 模型")
        return self
    
    def calculate_gbpa(self, X_test):
        """
        计算测试样本的 GBPA（广义基本概率指派）
        
        使用强约束方法（公式 19-20）计算每个样本对各已知类别的隶属度，
        并将剩余质量分配给空集 m(∅)。
        
        默认使用扩边界三角隶属度。可选启用高斯后备（use_gaussian_fallback=True）。
        evidence_mode='single' 时仅使用单子集质量；
        evidence_mode='pairwise' 时引入近似多子集质量并回流到单子集。
        
        参数:
            X_test (ndarray): 测试数据，形状 (n_samples, n_features)
        
        返回:
            gbpa_matrix (ndarray): GBPA 矩阵，形状 (n_samples, n_classes + 1)
                - 前 n_classes 列: 各已知类别的质量
                - 最后一列: 空集质量 m(∅)
            m_empty (ndarray): 空集质量数组，形状 (n_samples,)
        """
        n_samples, n_features = X_test.shape
        class_names = list(self.models.keys())
        n_classes = len(class_names)
        
        # 初始化 GBPA 矩阵（最后一列是 m(∅)）
        self.gbpa_matrix = np.zeros((n_samples, n_classes + 1))
        
        # 对每个样本计算 GBPA
        for i in range(n_samples):
            sample = X_test[i, :]
            memberships = np.zeros(n_classes)
            
            # 计算对每个类别的隶属度
            for c, cls in enumerate(class_names):
                params = self.models[cls]
                attr_m_tri = np.zeros(n_features)
                attr_m_gauss = np.zeros(n_features) if self.use_gaussian_fallback else None
                
                # 对每个特征计算隶属度
                for a in range(n_features):
                    x = sample[a]
                    p_min = params['min'][a]
                    p_mean = params['mean'][a]
                    p_max = params['max'][a]
                    p_std = params['std'][a]
                    
                    # 三角形隶属度函数（公式 19）
                    if p_max - p_min < 1e-10:
                        attr_m_tri[a] = 1.0 if abs(x - p_mean) < 1e-10 else 0.0
                    elif x <= p_min or x >= p_max:
                        attr_m_tri[a] = 0
                    elif x == p_mean:
                        attr_m_tri[a] = 1
                    elif x < p_mean:
                        denom = p_mean - p_min
                        attr_m_tri[a] = (x - p_min) / (denom + self.epsilon)
                    else:
                        denom = p_max - p_mean
                        attr_m_tri[a] = (p_max - x) / (denom + self.epsilon)
                    
                    if self.use_gaussian_fallback:
                        # 高斯隶属度函数（后备，处理三角形范围外的点）
                        attr_m_gauss[a] = np.exp(-0.5 * ((x - p_mean) / (p_std + self.epsilon)) ** 2)

                tri_mean = np.mean(attr_m_tri)
                if self.use_gaussian_fallback:
                    # 可选后备：仅当三角形隶属度几乎失效时启用
                    gauss_mean = np.mean(attr_m_gauss)
                    memberships[c] = gauss_mean * 0.9 if tri_mean < 0.01 else tri_mean
                else:
                    # 默认：保持强约束三角模型（含扩边界），避免机制重复
                    memberships[c] = tri_mean
            
            if self.evidence_mode == 'pairwise' and n_classes > 1:
                # 近似多子集质量：对每对类别分配 pair mass，并均分回流到两个单子集
                pair_boost = np.zeros(n_classes)
                for c1 in range(n_classes):
                    for c2 in range(c1 + 1, n_classes):
                        pair_mass = self.pairwise_scale * min(memberships[c1], memberships[c2])
                        pair_boost[c1] += 0.5 * pair_mass
                        pair_boost[c2] += 0.5 * pair_mass
                memberships = memberships + pair_boost
            
            total_mass = np.sum(memberships)
            
            # 归一化或分配给空集（公式 20）
            if total_mass >= 1:
                # 总质量 >= 1，归一化
                self.gbpa_matrix[i, :n_classes] = memberships / total_mass
                self.gbpa_matrix[i, -1] = 0
            else:
                # 总质量 < 1，剩余分配给空集
                self.gbpa_matrix[i, :n_classes] = memberships
                self.gbpa_matrix[i, -1] = 1.0 - total_mass
        
        # 提取 m(∅)
        self.m_empty = self.gbpa_matrix[:, -1]
        
        return self.gbpa_matrix, self.m_empty
    
    def compute_dynamic_threshold(self, m_empty=None):
        """
        计算动态阈值
        
        使用四分位距（IQR）方法计算动态阈值：
        τ = Q3 + β × IQR
        
        其中:
            - Q1: 第一四分位数（25%分位点）
            - Q3: 第三四分位数（75%分位点）
            - IQR = Q3 - Q1: 四分位距
            - β: 控制参数（默认 1.5，符合箱线图异常值标准）
        
        参数:
            m_empty (ndarray, optional): m(∅) 值数组
                如果为 None，使用已计算的 self.m_empty
        
        返回:
            threshold (float): 动态阈值 τ
        
        说明:
            动态阈值用于识别潜在未知样本。
            m(∅) > τ 的样本被认为是潜在的未知类别样本。
        """
        if m_empty is None:
            m_empty = self.m_empty
        
        if m_empty is None:
            raise ValueError("尚未计算 GBPA，请先调用 calculate_gbpa()")
        
        # 计算四分位数
        Q1 = np.percentile(m_empty, 25)  # 第一四分位数
        Q3 = np.percentile(m_empty, 75)  # 第三四分位数
        IQR = Q3 - Q1  # 四分位距
        
        # 动态阈值
        self.threshold = Q3 + self.beta * IQR
        
        print(f"   动态阈值：τ = {self.threshold:.4f} (Q1={Q1:.4f}, Q3={Q3:.4f}, IQR={IQR:.4f})")
        
        return self.threshold
    
    def detect_unknown_classes(self, X_test, m_empty=None):
        """
        检测未知类别
        
        步骤:
            1. 使用动态阈值识别潜在未知样本
            2. 基于密度（DBSCAN）确认新类别
        
        参数:
            X_test (ndarray): 测试数据，形状 (n_samples, n_features)
            m_empty (ndarray, optional): m(∅) 值数组
        
        返回:
            unknown_labels (ndarray): 未知类别标签，形状 (n_samples,)
                - -1: 已知类别
                - >=0: 新类别编号
            unknown_info (dict): 未知类别信息字典，包含:
                - n_unknown_clusters: 确认的未知类别数
                - n_potential_unknown: 潜在未知样本数
                - n_confirmed_unknown: 确认的未知样本数
                - threshold: 使用的动态阈值
                - dbscan_eps: DBSCAN的eps参数
        
        算法说明:
            1. 使用动态阈值 τ 筛选潜在未知样本: m(∅) > τ
            2. 对潜在未知样本使用 DBSCAN 进行密度聚类
            3. 每个密度簇被认为是一个新的未知类别
            4. DBSCAN的eps参数通过k-distance图自动确定
        """
        if m_empty is None:
            m_empty = self.m_empty
        
        if m_empty is None:
            raise ValueError("尚未计算 GBPA")
        
        # 计算动态阈值（如果尚未计算）
        if self.threshold is None:
            self.compute_dynamic_threshold(m_empty)
        
        n_samples = X_test.shape[0]
        
        # 标记潜在未知样本: m(∅) > 阈值
        potential_unknown_mask = m_empty > self.threshold
        potential_unknown_indices = np.where(potential_unknown_mask)[0]
        
        print(f"   潜在未知样本数：{len(potential_unknown_indices)} / {n_samples}")
        
        # 初始化所有样本为已知类别（-1）
        self.unknown_labels = np.full(n_samples, -1, dtype=int)
        
        # 如果没有潜在未知样本，直接返回
        if len(potential_unknown_indices) == 0:
            return self.unknown_labels, {'n_unknown_clusters': 0}
        
        # 基于密度的聚类确认新类别
        potential_unknown_data = X_test[potential_unknown_indices]
        
        # 使用 DBSCAN 思想进行密度聚类
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors
        
        # 自动确定 eps 参数
        k = min(self.min_samples, len(potential_unknown_data) - 1)
        if k > 0:
            neighbors = NearestNeighbors(n_neighbors=k+1)
            neighbors_fit = neighbors.fit(potential_unknown_data)
            distances, indices = neighbors_fit.kneighbors(potential_unknown_data)
            k_distances = distances[:, -1]  # 第 k 个邻居的距离
            
            # 使用 k-distance 的中位数作为 eps
            eps = np.median(k_distances) * 1.5
        else:
            eps = 0.5
        
        # 执行 DBSCAN
        db = DBSCAN(eps=eps, min_samples=self.min_samples)
        db_labels = db.fit_predict(potential_unknown_data)
        
        # 统计新类别（排除噪声点 -1）
        unique_db_labels = set(db_labels)
        n_unknown_clusters = len([l for l in unique_db_labels if l >= 0])
        
        # 分配未知类别标签
        for i, db_label in enumerate(db_labels):
            if db_label >= 0:  # 核心点或边界点
                original_idx = potential_unknown_indices[i]
                self.unknown_labels[original_idx] = db_label
            # else: 噪声点，保持 -1（已知类别）
        
        # 重新编号，使连续
        unique_unknown = sorted(set(self.unknown_labels[self.unknown_labels >= 0]))
        label_map = {old: new for new, old in enumerate(unique_unknown)}
        for i in range(n_samples):
            if self.unknown_labels[i] >= 0:
                self.unknown_labels[i] = label_map[self.unknown_labels[i]]
        
        unknown_info = {
            'n_unknown_clusters': n_unknown_clusters,
            'n_potential_unknown': len(potential_unknown_indices),
            'n_confirmed_unknown': np.sum(self.unknown_labels >= 0),
            'threshold': self.threshold,
            'dbscan_eps': eps,
            'evidence_mode': self.evidence_mode
        }
        
        print(f"   确认的未知类别数：{n_unknown_clusters}")
        print(f"   DBSCAN 参数：eps={eps:.4f}")
        
        return self.unknown_labels, unknown_info
    
    def get_evidence_distance(self, m1, m2):
        """
        计算两个 BPA 之间的 Jousselme 证据距离
        
        Jousselme 距离公式:
            d(m1, m2) = sqrt(0.5 * (m1-m2)^T * D * (m1-m2))
        
        其中 D 是交集矩阵，D(A,B) = |A∩B| / |A∪B|
        
        参数:
            m1 (ndarray): 第一个 BPA 向量
            m2 (ndarray): 第二个 BPA 向量
        
        返回:
            distance (float): 证据距离
        
        说明:
            本实现采用简化版本，假设焦元都是单元素集合，
            因此交集矩阵 D 为单位矩阵。
        """
        m1 = np.array(m1).flatten()
        m2 = np.array(m2).flatten()
        
        n = len(m1)
        
        # 构建交集矩阵 D（简化：假设都是单元素焦元）
        D = np.eye(n)
        
        diff = m1 - m2
        distance = np.sqrt(0.5 * diff @ D @ diff)
        
        return distance
    
    def compute_average_evidence_distance(self):
        """
        计算所有样本对的平均证据距离
        
        使用采样策略避免 O(n²) 复杂度。
        
        返回:
            avg_distance (float): 平均证据距离
        """
        if self.gbpa_matrix is None:
            raise ValueError("尚未计算 GBPA")
        
        n_samples = self.gbpa_matrix.shape[0]
        total_distance = 0
        count = 0
        
        # 采样计算（避免 O(n²) 复杂度）
        max_pairs = 1000
        step = max(1, n_samples // int(np.sqrt(max_pairs)))
        
        for i in range(0, n_samples, step):
            for j in range(i + 1, n_samples, step):
                d = self.get_evidence_distance(
                    self.gbpa_matrix[i, :], 
                    self.gbpa_matrix[j, :]
                )
                total_distance += d
                count += 1
        
        avg_distance = total_distance / (count + self.epsilon)
        
        return avg_distance


if __name__ == '__main__':
    # 简单测试
    from sklearn.datasets import make_blobs
    from sklearn.model_selection import train_test_split
    
    print("=" * 60)
    print("Enhanced GBPA 模块测试")
    print("=" * 60)
    
    # 生成包含未知类别的数据
    # 已知类别: 3个中心
    X_known, y_known = make_blobs(n_samples=200, centers=3, 
                                   n_features=2, random_state=42)
    # 未知类别: 1个新中心（远离已知类别）
    X_unknown, _ = make_blobs(n_samples=50, centers=1, 
                              n_features=2, center=(10, 10), random_state=43)
    
    X_train = X_known
    y_train = y_known
    X_test = np.vstack([X_known, X_unknown])
    y_test = np.concatenate([y_known, -np.ones(50, dtype=int)])
    
    # 创建和训练 GBPA 模型
    print("\n[1] 训练 GBPA 模型...")
    gbpa = EnhancedGBPA(beta=1.5, min_samples=5)
    gbpa.train_models(X_train, y_train)
    
    # 计算 GBPA
    print("\n[2] 计算 GBPA...")
    gbpa_matrix, m_empty = gbpa.calculate_gbpa(X_test)
    
    print(f"\nm(∅) 统计:")
    print(f"   均值：{np.mean(m_empty):.4f}")
    print(f"   标准差：{np.std(m_empty):.4f}")
    print(f"   最大值：{np.max(m_empty):.4f}")
    
    # 检测未知类别
    print("\n[3] 检测未知类别...")
    unknown_labels, info = gbpa.detect_unknown_classes(X_test)
    
    print(f"\n未知类别检测结果:")
    for key, value in info.items():
        print(f"   {key}: {value}")
    
    # 评估检测准确率
    true_unknown = (y_test == -1)
    pred_unknown = (unknown_labels >= 0)
    
    if np.sum(true_unknown) > 0:
        recall = np.sum(pred_unknown[true_unknown]) / np.sum(true_unknown)
        print(f"\n未知类别召回率：{recall:.2%}")
    
    if np.sum(pred_unknown) > 0:
        precision = np.sum(true_unknown[pred_unknown]) / np.sum(pred_unknown)
        print(f"未知类别精确率：{precision:.2%}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
