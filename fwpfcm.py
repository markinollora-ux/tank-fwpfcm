# -*- coding: utf-8 -*-
"""
特征加权可能性模糊 C 均值聚类模块 (FWPFCM)

本模块实现了技术方案中的核心聚类算法：
- 特征加权可能性模糊C均值（FWPFCM）
- 支持 GBPA 引导的特征权重初始化（创新点1）

作者: Lingma
日期: 2026-03-13
版本: 1.0

核心功能:
    1. 特征加权可能性模糊C均值聚类
    2. GBPA引导的特征权重初始化
    3. 隶属度和典型性联合优化

算法说明:
    FWPFCM 结合了 FCM（模糊C均值）和 PCM（可能性C均值）的优点：
    - FCM 部分: 通过隶属度 U 考虑样本对所有类别的相对关系
    - PCM 部分: 通过典型性 T 考虑样本对单个类别的绝对关系
    - 特征加权: 通过权重 W 自动学习特征重要性

参考文献:
    - Fuzzy C-Means (FCM)
    - Possibilistic C-Means (PCM)
    - Feature Weighted Clustering
"""

import numpy as np
from scipy.spatial.distance import cdist


class FWPFCM:
    """
    特征加权可能性模糊 C 均值聚类
    
    该类实现了 FWPFCM 算法，结合了 FCM 的隶属度和 PCM 的典型性，
    同时引入特征权重机制，能够自动学习特征重要性。
    
    参数:
        n_clusters (int): 聚类数目 K
        
        m (float): 模糊指数，默认 2.0
            - 控制隶属度的模糊程度
            - m=1 时为硬聚类，m越大越模糊
            - 通常取值范围 [1.5, 3]
        
        eta (float): 可能性指数，默认 2.0
            - 控制典型性的衰减速度
            - 类似于 FCM 中的 m
        
        lambda_w (float): 特征权重正则化参数，默认 0.5
            - 控制特征权重的稀疏性
            - 越大权重越均匀，越小权重越稀疏
        
        max_iter (int): 最大迭代次数，默认 100
        
        tol (float): 收敛容差，默认 1e-5
            - 当聚类中心变化小于此值时认为收敛
        
        random_state (int): 随机种子，用于结果复现
        
        weight_method (str): 权重更新方法，默认 'exponential'
            - 'exponential': 指数权重（softmax风格），适合类别分离的数据
            - 'inverse': 倒数权重（1/(E_f+λ)），适合类别重叠的数据
            - 'adaptive': 自适应选择，根据聚类紧密度动态切换
        
        anneal_m (bool): 是否使用模糊指数退火，默认 False
            - 开启后 m 从较大值逐步减小到目标值
            - 有助于避免局部最优
    
    属性:
        centers (ndarray): 聚类中心，形状 (n_clusters, n_features)
        U (ndarray): 隶属度矩阵，形状 (n_clusters, n_samples)
        T (ndarray): 典型性矩阵，形状 (n_clusters, n_samples)
        W (ndarray): 特征权重，形状 (n_features,)
        labels (ndarray): 硬聚类标签，形状 (n_samples,)
        n_iter (int): 实际迭代次数
        J_history (list): 目标函数值历史
    
    示例:
        >>> from fwpfcm import FWPFCM
        >>> model = FWPFCM(n_clusters=3, m=2.0, random_state=42)
        >>> model.fit(X, y_train=y_train, gbpa_empty_mass=m_empty)
        >>> labels = model.labels
        >>> print(f"特征权重: {model.W}")
    """
    
    def __init__(self, n_clusters=3, m=2.0, eta=2.0, lambda_w=0.1, 
                 max_iter=100, tol=1e-5, random_state=None, n_init=3,
                 weight_method='ratio', anneal_m=False,
                 a=1.0, b=0.5, weight_beta=2.0, warmup_iter=15,
                 enable_degenerate_fix=True, enable_entropy_monitor=True):
        """
        初始化 FWPFCM 对象
        
        参数:
            n_clusters: 聚类数目
            m: 模糊指数
            eta: 可能性指数
            lambda_w: 特征权重正则化参数
            max_iter: 最大迭代次数
            tol: 收敛容差
            random_state: 随机种子
            n_init: 多次重启次数，选择最优目标函数值的结果
            weight_method: 权重更新方法 ('ratio', 'exponential', 'inverse', 'adaptive')
            anneal_m: 是否使用模糊指数退火
            a: 隶属度在中心更新中的系数（U部分）
            b: 典型性在中心更新中的系数（T部分）
            weight_beta: 比率公式中的权重指数（默认2.0）
            warmup_iter: FCM热身迭代次数（默认15）
            enable_degenerate_fix: 是否启用簇退化检测与修复
            enable_entropy_monitor: 是否启用权重熵监控
        """
        self.n_clusters = n_clusters
        self.m = m
        self.eta = eta
        self.lambda_w = lambda_w
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.n_init = n_init
        self.weight_method = weight_method
        self.anneal_m = anneal_m
        self.a = a
        self.b = b
        self.weight_beta = weight_beta
        self.warmup_iter = warmup_iter
        self.enable_degenerate_fix = enable_degenerate_fix
        self.enable_entropy_monitor = enable_entropy_monitor
        
        # 结果属性
        self.centers = None  # 聚类中心
        self.U = None        # 隶属度矩阵
        self.T = None        # 典型性矩阵
        self.W = None        # 特征权重
        self.labels = None   # 聚类标签
        self.n_iter = 0      # 迭代次数
        self.J_history = []  # 目标函数历史
        self.gamma = None    # 典型性尺度参数（每簇一个）
        self.degenerate_fix_stats = {'checks': 0, 'triggered': 0, 'clusters_fixed': 0, 'trigger_rate': 0.0}
        self.weight_monitor = {'entropy': [], 'norm_entropy': [], 'collapse_events': 0}
        self.sample_weights = None  # 样本权重 w_i（可选）
    
    def _initialize_weights_gbpa(self, X, y_train, gbpa_empty_mass):
        """
        使用 GBPA 引导初始化特征权重（改进版）
        
        改进点：
        1. Fisher 判别比替代简单均值差：F_f = S_between / S_within
           更好地处理不平衡类别（加权类间方差）
        2. m(∅) 仅使用外部 GBPA 输出（禁止在 FWPFCM 内部重算）
        3. 维度自适应正则化：高维特征强正则化防止权重过度集中
        
        参数:
            X (ndarray): 训练数据，形状 (n_samples, n_features)
            y_train (ndarray): 训练标签，形状 (n_samples,)
            gbpa_empty_mass (ndarray): 每个样本的 m(∅) 值，形状 (n_samples,)
        
        返回:
            w (ndarray): 特征权重，形状 (n_features,)
        """
        n_samples, n_features = X.shape
        classes = np.unique(y_train)
        n_classes = len(classes)
        if len(gbpa_empty_mass) != n_samples:
            raise ValueError("gbpa_empty_mass 长度必须与样本数一致")
        
        # ==========================================
        # 1. Fisher 判别比（加权版，处理不平衡）
        # ==========================================
        # 全局均值
        global_mean = np.mean(X, axis=0)
        
        # 计算每个类的均值、方差和样本数
        class_means = np.zeros((n_classes, n_features))
        class_vars = np.zeros((n_classes, n_features))
        class_counts = np.zeros(n_classes)
        
        for ci, c in enumerate(classes):
            mask = (y_train == c)
            class_counts[ci] = np.sum(mask)
            class_means[ci] = np.mean(X[mask], axis=0)
            class_vars[ci] = np.var(X[mask], axis=0) + 1e-10
        
        # 类间方差 S_between_f = Σ_c n_c × (μ_c - μ_global)²
        S_between = np.zeros(n_features)
        for ci in range(n_classes):
            S_between += class_counts[ci] * (class_means[ci] - global_mean) ** 2
        
        # 类内方差 S_within_f = Σ_c n_c × σ²_c
        S_within = np.zeros(n_features)
        for ci in range(n_classes):
            S_within += class_counts[ci] * class_vars[ci]
        
        # Fisher 比
        F_ratio = S_between / (S_within + 1e-10)
        
        # ==========================================
        # 2. 结合 Fisher 比和外部 m(∅) 计算权重
        # ==========================================
        # 注意：这里不再在 FWPFCM 内部重算 m(∅)，仅消费 GBPA 输出。
        # 由于 gbpa_empty_mass 是样本级信号（非特征级），它用于调节全局正则强度，
        # 而不是构造“特征级 m(∅)”。
        unknown_pressure = float(np.mean(np.clip(gbpa_empty_mass, 0.0, 1.0)))
        w = F_ratio.copy()
        
        # ==========================================
        # 4. 维度自适应正则化
        # ==========================================
        # 高维时（>10维），与均匀权重混合防止过度集中
        if n_features > 10:
            reg_strength = min(0.5, n_features / 50.0)  # 维度越高正则化越强
        elif n_features <= 5:
            reg_strength = 0.3  # 低维也适度正则化（Knowledge等数据集）
        else:
            reg_strength = 0.1
        
        # 多类(>4类)时额外增加正则化，防止Fisher比被大类主导
        if n_classes > 4:
            reg_strength = min(reg_strength + 0.1, 0.5)
        # 未知压力高时进一步增强正则化，抑制过度自信权重
        reg_strength = min(reg_strength + 0.2 * unknown_pressure, 0.6)
        
        w = w / (np.sum(w) + 1e-10)  # 先归一化
        w_uniform = np.ones(n_features) / n_features
        w = (1 - reg_strength) * w + reg_strength * w_uniform
        
        # 最终归一化
        w = w / (np.sum(w) + 1e-10)
        
        return w
    
    def _initialize_parameters(self, X, init_weights=None, init_centers=None, init_U=None, init_T=None):
        """
        初始化聚类参数
        
        参数:
            X (ndarray): 输入数据，形状 (n_samples, n_features)
            init_weights (ndarray, optional): 初始特征权重
        
        说明:
            使用 K-means++ 思想初始化聚类中心：
            1. 随机选择第一个中心
            2. 对于每个后续中心，以概率选择距离现有中心最远的点
        """
        n_samples, n_features = X.shape
        
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # 初始化特征权重（提前初始化，用于加权距离计算）
        if init_weights is not None:
            self.W = init_weights.copy()
        else:
            self.W = np.ones(n_features) / n_features  # 均匀权重
        
        # 1) 初始化聚类中心
        if init_centers is not None:
            centers = np.asarray(init_centers, dtype=float)
            if centers.shape != (self.n_clusters, n_features):
                raise ValueError("init_centers 形状必须为 (n_clusters, n_features)")
            self.centers = centers.copy()
        else:
            # 使用 K-means++ 思想初始化聚类中心（使用加权距离）
            center_indices = [np.random.randint(n_samples)]
            for _ in range(1, self.n_clusters):
                centers_arr = X[center_indices]
                min_distances = np.full(n_samples, np.inf)
                for c_idx in range(len(center_indices)):
                    diff = X - centers_arr[c_idx]
                    dist = np.sqrt(np.sum(self.W * (diff ** 2), axis=1))
                    min_distances = np.minimum(min_distances, dist)
                probabilities = min_distances ** 2
                probabilities /= np.sum(probabilities) + 1e-10
                next_index = np.random.choice(n_samples, p=probabilities)
                center_indices.append(next_index)
            self.centers = X[center_indices].copy()
        
        # 2) 初始化隶属度 U（若提供则直接使用；否则按距离公式初始化）
        if init_U is not None:
            U0 = np.asarray(init_U, dtype=float)
            if U0.shape != (self.n_clusters, n_samples):
                raise ValueError("init_U 形状必须为 (n_clusters, n_samples)")
            self.U = np.clip(U0.copy(), 1e-10, 1.0 - 1e-10)
            self.U = self.U / (np.sum(self.U, axis=0, keepdims=True) + 1e-20)
        else:
            distances = np.zeros((self.n_clusters, n_samples))
            for k in range(self.n_clusters):
                diff = X - self.centers[k, :]
                distances[k, :] = np.sqrt(np.sum(self.W * (diff ** 2), axis=1))
            distances = np.clip(distances, 1e-10, None)
            self.U = np.zeros((self.n_clusters, n_samples))
            for i in range(n_samples):
                for k in range(self.n_clusters):
                    denominator = 0.0
                    for j in range(self.n_clusters):
                        ratio = distances[k, i] / distances[j, i]
                        denominator += ratio ** (2 / (self.m - 1))
                    self.U[k, i] = 1.0 / (denominator + 1e-10)
            self.U = np.clip(self.U, 1e-10, 1.0 - 1e-10)
            self.U = self.U / (np.sum(self.U, axis=0, keepdims=True) + 1e-20)
        
        # 3) 初始化典型性 T（若提供则直接使用；否则按距离初始化）
        if init_T is not None:
            T0 = np.asarray(init_T, dtype=float)
            if T0.shape != (self.n_clusters, n_samples):
                raise ValueError("init_T 形状必须为 (n_clusters, n_samples)")
            self.T = np.clip(T0.copy(), 1e-10, 1.0 - 1e-10)
            # gamma 至少需要初始化，供后续典型性更新使用
            self.gamma = np.ones(self.n_clusters)
        else:
            # 若上面直接提供了 init_U 但未提供 distances，则在此重新计算
            if init_U is not None:
                distances = np.zeros((self.n_clusters, n_samples))
                for k in range(self.n_clusters):
                    diff = X - self.centers[k, :]
                    distances[k, :] = np.sqrt(np.sum(self.W * (diff ** 2), axis=1))
                distances = np.clip(distances, 1e-10, None)
            self.T = np.zeros((self.n_clusters, n_samples))
            self.gamma = np.ones(self.n_clusters)
            for k in range(self.n_clusters):
                eta_k = np.mean(distances[k, :] ** 2) + 1e-10
                self.T[k, :] = 1 / (1 + (distances[k, :] ** 2 / eta_k) ** (1 / (self.eta - 1)))
                self.gamma[k] = eta_k
            self.T = np.clip(self.T, 0.1, 0.9)
    
    def _update_centers(self, X, current_m=None):
        """
        更新聚类中心
        
        改进公式：使用加权和 a * U^m + b * T^eta 代替乘积
            v_k = Σ_i (a * u_{ik}^m + b * t_{ik}^η) × x_i / Σ_i (a * u_{ik}^m + b * t_{ik}^η)
        
        参数:
            X (ndarray): 输入数据
            current_m (float): 当前模糊指数
        """
        if current_m is None:
            current_m = self.m
        n_features = X.shape[1]
        
        for k in range(self.n_clusters):
            # 改进：使用加权和代替乘积
            uk = self.U[k, :] ** current_m
            tk = self.T[k, :] ** self.eta
            
            combined = self.a * uk + self.b * tk
            if self.sample_weights is not None:
                combined = combined * self.sample_weights
            combined_sum = np.sum(combined)
            
            if combined_sum > 1e-10:
                self.centers[k, :] = (combined @ X) / combined_sum
    
    def _update_membership(self, X, current_m=None):
        """
        更新隶属度矩阵（向量化版本）
        
        根据 FCM 公式，隶属度表示样本对各簇的相对归属程度:
            u_{ik} = 1 / Σ_j (d_{ik} / d_{ij})^{2/(m-1)}
        
        其中 d_{ik} 是样本 i 到中心 k 的特征加权距离。
        
        参数:
            X (ndarray): 输入数据
            current_m (float): 当前模糊指数（支持退火）
        """
        if current_m is None:
            current_m = self.m
        
        n_samples = X.shape[0]
        
        # 计算加权距离平方（向量化）
        dist_sq = np.zeros((self.n_clusters, n_samples))
        for k in range(self.n_clusters):
            diff = X - self.centers[k, :]
            dist_sq[k, :] = np.sum(self.W * (diff ** 2), axis=1)
        
        # 避免除零
        dist_sq = np.clip(dist_sq, 1e-20, None)
        
        # 向量化更新隶属度
        exponent = 1.0 / (current_m - 1.0)
        
        # u_{ik} = 1 / Σ_j (d²_{ik}/d²_{ij})^{1/(m-1)}
        # 等价于 u_{ik} = d²_{ik}^{-1/(m-1)} / Σ_j d²_{ij}^{-1/(m-1)}
        inv_dist_pow = dist_sq ** (-exponent)
        sum_inv = np.sum(inv_dist_pow, axis=0, keepdims=True)
        self.U = inv_dist_pow / (sum_inv + 1e-20)
        
        # 数值安全
        self.U = np.clip(self.U, 1e-10, 1.0 - 1e-10)
    
    def _update_typicality(self, X, current_eta=None):
        """
        更新典型性矩阵
        
        使用标准 gamma 估计:
            gamma_k = Σ_i u_{ik}^m × d_{ik}² / Σ_i u_{ik}^m
            t_{ik} = 1 / (1 + (b × d_{ik}² / gamma_k)^{1/(η-1)})
        
        参数:
            X (ndarray): 输入数据
            current_eta (float): 当前可能性指数
        """
        if current_eta is None:
            current_eta = self.eta
            
        n_samples, n_features = X.shape
        
        for k in range(self.n_clusters):
            diff = X - self.centers[k, :]
            dist_sq = np.sum(self.W * (diff ** 2), axis=1)
            
            # 标准 gamma 估计
            uk = self.U[k, :] ** self.m
            uk_sum = np.sum(uk) + 1e-10
            gamma_k = np.sum(uk * dist_sq) / uk_sum + 1e-10
            self.gamma[k] = gamma_k
            
            # 典型性更新，使用 b 参数控制衰减
            self.T[k, :] = 1 / (1 + (self.b * dist_sq / gamma_k) ** (1 / (current_eta - 1 + 1e-10)))
            self.T[k, :] = np.clip(self.T[k, :], 1e-10, 1 - 1e-10)
    
    def _update_weights(self, X, current_m=None):
        """
        更新特征权重（多策略支持 + 高维自适应正则化）
        
        支持四种权重更新策略：
        1. ratio: 比率公式（推荐，最稳定）
        2. exponential: 指数权重（softmax风格）
        3. inverse: 倒数权重
        4. adaptive: 自适应选择
        
        改进点（迭代过程中的正则化）：
        - 高维（>10维）：与均匀权重动态混合，防止权重坍缩到少数特征
        - 权重熵监控：当权重熵过低（集中度过高），增强正则化
        - 权重平滑：新旧权重加权平均，避免剧烈震荡
        
        参数:
            X (ndarray): 输入数据
            current_m (float): 当前模糊指数
        """
        if current_m is None:
            current_m = self.m
            
        n_features = X.shape[1]
        
        # 保存旧权重用于平滑
        W_old = self.W.copy()
        
        # 计算每个特征的聚类误差 D_j
        D_j = np.zeros(n_features)
        for f in range(n_features):
            for k in range(self.n_clusters):
                uk = self.U[k, :] ** current_m
                tk = self.T[k, :] ** self.eta
                
                diff = X[:, f] - self.centers[k, f]
                comb = (self.a * uk + self.b * tk)
                if self.sample_weights is not None:
                    comb = comb * self.sample_weights
                D_j[f] += np.sum(comb * (diff ** 2))
        
        # 避免除零
        D_j = np.clip(D_j, 1e-20, None)
        
        method = self.weight_method
        
        if method == 'ratio':
            self.W = self._compute_ratio_weights(D_j, n_features)
        elif method == 'adaptive':
            w_ratio = self._compute_ratio_weights(D_j, n_features)
            w_exp = self._compute_exponential_weights(D_j, n_features)
            
            entropy_ratio = -np.sum(w_ratio * np.log(w_ratio + 1e-20))
            max_entropy = np.log(n_features)
            norm_entropy = entropy_ratio / (max_entropy + 1e-10)
            
            alpha = norm_entropy
            self.W = alpha * w_ratio + (1 - alpha) * w_exp
        elif method == 'inverse':
            self.W = self._compute_inverse_weights(D_j, n_features)
        else:  # exponential
            self.W = self._compute_exponential_weights(D_j, n_features)
        
        # 归一化
        self.W = self.W / (np.sum(self.W) + 1e-10)
        self.W = np.clip(self.W, 1e-10, 1)
        self.W = self.W / (np.sum(self.W) + 1e-10)
        
        # ---- 高维自适应正则化（迭代过程中，仅极端情况介入） ----
        reg_applied = False
        if n_features > 10:
            # 计算当前权重熵
            w_entropy = -np.sum(self.W * np.log(self.W + 1e-20))
            max_entropy = np.log(n_features)
            norm_entropy = w_entropy / (max_entropy + 1e-10)
            
            # 只有熵极低（<0.4，严重坍缩）时才介入正则化
            if norm_entropy < 0.4:
                # 温和混合：仅补救极端坍缩
                reg_strength = min(0.2, (0.4 - norm_entropy) * 0.8)
                reg_strength = np.clip(reg_strength, 0.02, 0.2)
                w_uniform = np.ones(n_features) / n_features
                self.W = (1 - reg_strength) * self.W + reg_strength * w_uniform
                self.W = self.W / (np.sum(self.W) + 1e-10)
                reg_applied = True
        
        # ---- 权重平滑（温和，防止震荡但不阻碍收敛） ----
        smooth_alpha = 0.85  # 新权重占85%，保留更多新信息
        self.W = smooth_alpha * self.W + (1 - smooth_alpha) * W_old
        self.W = self.W / (np.sum(self.W) + 1e-10)
        
        if self.enable_entropy_monitor:
            w_entropy = -np.sum(self.W * np.log(self.W + 1e-20))
            max_entropy = np.log(n_features)
            norm_entropy = w_entropy / (max_entropy + 1e-10)
            self.weight_monitor['entropy'].append(float(w_entropy))
            self.weight_monitor['norm_entropy'].append(float(norm_entropy))
            if reg_applied:
                self.weight_monitor['collapse_events'] += 1
    
    def _compute_ratio_weights(self, D_j, n_features):
        """
        比率公式权重（最稳定的方法）
        
        W[j] = 1 / Σ_k (D_j/D_k)^{1/(beta-1)}
        
        当 beta=2 时退化为 W[j] = 1/Σ_k (D_j/D_k) = D_j^{-1} / Σ_k D_k^{-1}
        """
        beta = self.weight_beta
        exponent = 1.0 / (beta - 1.0 + 1e-10)
        
        w = np.zeros(n_features)
        for j in range(n_features):
            denom = 0
            for k in range(n_features):
                denom += (D_j[j] / (D_j[k] + 1e-20)) ** exponent
            w[j] = 1.0 / (denom + 1e-20)
        
        w = w / (np.sum(w) + 1e-10)
        
        # 与均匀权重混合（lambda_w 控制正则化程度）
        w_uniform = np.ones(n_features) / n_features
        w = (1 - self.lambda_w) * w + self.lambda_w * w_uniform
        return w
    
    def _compute_exponential_weights(self, E_f, n_features):
        """指数权重（softmax风格）"""
        h = np.median(E_f) + 1e-10
        log_w = -E_f / h
        log_w = log_w - np.max(log_w)  # 数值稳定性
        w_exp = np.exp(log_w)
        w_exp = w_exp / (np.sum(w_exp) + 1e-10)
        
        # 与均匀权重混合
        w_uniform = np.ones(n_features) / n_features
        w = (1 - self.lambda_w) * w_exp + self.lambda_w * w_uniform
        return w
    
    def _compute_inverse_weights(self, E_f, n_features):
        """倒数权重（适合类别重叠数据）"""
        # lambda 控制平滑程度
        lambda_reg = np.median(E_f) * 0.1 + 1e-10
        w_inv = 1.0 / (E_f + lambda_reg)
        w_inv = w_inv / (np.sum(w_inv) + 1e-10)
        
        # 与均匀权重混合
        w_uniform = np.ones(n_features) / n_features
        w = (1 - self.lambda_w) * w_inv + self.lambda_w * w_uniform
        return w
    
    def _compute_objective(self, X):
        """
        计算目标函数值
        
        改进的 FWPFCM 目标函数:
            J = Σ_k Σ_i (a × u_{ik}^m + b × t_{ik}^η) × ||x_i - v_k||_W²
                + Σ_k γ_k Σ_i (1 - t_{ik})^η
                + λ_w × Σ_f w_f²
        
        参数:
            X (ndarray): 输入数据
        
        返回:
            J (float): 目标函数值
        """
        J = 0
        
        for k in range(self.n_clusters):
            uk = self.U[k, :] ** self.m
            tk = self.T[k, :] ** self.eta
            
            diff = X - self.centers[k, :]
            dist_sq = np.sum(self.W * (diff ** 2), axis=1)
            
            comb = (self.a * uk + self.b * tk)
            if self.sample_weights is not None:
                comb = comb * self.sample_weights
            J += np.sum(comb * dist_sq)
            if self.gamma is not None:
                J += self.gamma[k] * np.sum((1.0 - self.T[k, :]) ** self.eta)
        
        # 添加权重正则化项
        J += self.lambda_w * np.sum(self.W ** 2)
        
        return J
    
    def _run_fcm_warmup(self, X, current_m=None, warmup_iter=None):
        """
        FCM 热身阶段：在正式 FWPFCM 迭代前先跑几轮纯 FCM
        获得稳定的隶属度矩阵和聚类中心作为初始值
        
        参数:
            X: 输入数据
            current_m: 模糊指数
            warmup_iter: 热身迭代次数
        """
        if current_m is None:
            current_m = self.m
        if warmup_iter is None:
            warmup_iter = self.warmup_iter
            
        n_samples = X.shape[0]
        
        for wi in range(warmup_iter):
            # 1. 更新隶属度（纯 FCM，不用权重）
            dist_sq = np.zeros((self.n_clusters, n_samples))
            for k in range(self.n_clusters):
                diff = X - self.centers[k, :]
                dist_sq[k, :] = np.sum(self.W * (diff ** 2), axis=1)
            dist_sq = np.clip(dist_sq, 1e-20, None)
            
            exponent = 1.0 / (current_m - 1.0)
            inv_dist_pow = dist_sq ** (-exponent)
            sum_inv = np.sum(inv_dist_pow, axis=0, keepdims=True)
            self.U = inv_dist_pow / (sum_inv + 1e-20)
            self.U = np.clip(self.U, 1e-10, 1.0 - 1e-10)
            
            # 2. 更新中心（纯 FCM，只用 U^m）
            for k in range(self.n_clusters):
                uk = self.U[k, :] ** current_m
                uk_sum = np.sum(uk) + 1e-10
                self.centers[k, :] = (uk @ X) / uk_sum
            
            # 3. 热身中也检测簇退化
            if self.enable_degenerate_fix and wi > 0 and wi % 5 == 0:
                self._fix_degenerate_clusters(X, current_m)
    
    def _fix_degenerate_clusters(self, X, current_m=None):
        """
        检测并修复退化的簇（增强版）
        
        改进点：
        1. 动态阈值：基于期望簇大小 N/K 的比例，而非固定 1%
        2. 隶属度集中度检测：如果某簇对所有样本的最大隶属度都低于阈值，
           说明该簇"名存实亡"，即使硬标签分配了样本也无实际意义
        3. 多策略重初始化：
           a. 优先从最大簇的高密度边缘区域拆分（找离中心 1~2σ 距离的区域）
           b. 备选：从全局最高残差区域重置
        
        参数:
            X: 输入数据
            current_m: 当前模糊指数
        
        返回:
            fixed_count (int): 本次修复的退化簇数量
        """
        if current_m is None:
            current_m = self.m
        
        n_samples, n_features = X.shape
        hard_labels = np.argmax(self.U, axis=0)
        cluster_sizes = np.array([np.sum(hard_labels == k) for k in range(self.n_clusters)])
        
        # ---- 动态退化阈值 ----
        # 期望簇大小 = N / K，退化阈值取期望的 10% 或最少 3 个样本
        expected_size = n_samples / self.n_clusters
        min_size = max(3, int(expected_size * 0.10))
        
        # ---- 检测退化簇（双重标准） ----
        degenerate_clusters = set()
        
        # 标准1: 硬标签分配的样本数过少
        size_degenerate = set(np.where(cluster_sizes < min_size)[0])
        degenerate_clusters.update(size_degenerate)
        
        # 标准2: 隶属度集中度过低（该簇对任何样本的隶属度都不够高）
        for k in range(self.n_clusters):
            max_membership_k = np.max(self.U[k, :])
            # 如果该簇对最"忠实"样本的隶属度都低于 1/K * 1.5，则认为退化
            membership_threshold = 1.5 / self.n_clusters
            if max_membership_k < membership_threshold:
                degenerate_clusters.add(k)
        
        degenerate_clusters = sorted(degenerate_clusters)
        
        if len(degenerate_clusters) == 0:
            return 0
        
        # 按大小排序的正常簇（大到小）
        normal_clusters = [k for k in range(self.n_clusters) if k not in degenerate_clusters]
        if len(normal_clusters) == 0:
            return 0
        
        normal_clusters_sorted = sorted(normal_clusters, key=lambda k: -cluster_sizes[k])
        
        for idx, k in enumerate(degenerate_clusters):
            # 选择源簇：从不同的大簇轮流拆分
            source_cluster = normal_clusters_sorted[idx % len(normal_clusters_sorted)]
            source_mask = (hard_labels == source_cluster)
            source_data = X[source_mask]
            
            if len(source_data) < 4:
                # 源簇也太小，从全局高残差区域重置
                all_dists = np.zeros(n_samples)
                for j in range(self.n_clusters):
                    if j not in degenerate_clusters:
                        diff = X - self.centers[j, :]
                        d = np.sqrt(np.sum(self.W * (diff ** 2), axis=1))
                        all_dists += d
                # 选全局距离所有正常中心最远的点
                farthest_idx = np.argmax(all_dists)
                perturbation = np.random.randn(n_features) * 0.01
                self.centers[k] = X[farthest_idx] + perturbation
                continue
            
            # 策略A: 找源簇中距离中心 1~2σ 的边缘高密度区域
            distances = np.sqrt(np.sum(self.W * (source_data - self.centers[source_cluster]) ** 2, axis=1))
            mean_dist = np.mean(distances)
            std_dist = np.std(distances) + 1e-10
            
            # 选择 1σ ~ 2σ 范围内的点（边缘但不是离群）
            edge_mask = (distances > mean_dist + 0.5 * std_dist) & (distances < mean_dist + 2.5 * std_dist)
            
            if np.sum(edge_mask) >= 2:
                edge_data = source_data[edge_mask]
                # 从边缘点中选择密度最高的区域（用到最近邻距离的倒数作代理）
                if len(edge_data) > 5:
                    # 计算每个边缘点到其他边缘点的平均距离，选最小的（最密集的）
                    from scipy.spatial.distance import cdist as _cdist
                    pairwise = _cdist(edge_data, edge_data, 'euclidean')
                    np.fill_diagonal(pairwise, np.inf)
                    avg_nn_dist = np.mean(np.sort(pairwise, axis=1)[:, :3], axis=1)  # 3-NN
                    densest_idx = np.argmin(avg_nn_dist)
                    self.centers[k] = edge_data[densest_idx] + np.random.randn(n_features) * 0.005
                else:
                    # 边缘点不多，取中位点
                    self.centers[k] = np.median(edge_data, axis=0) + np.random.randn(n_features) * 0.005
            else:
                # 策略B: 回退到最远点（原始策略）
                farthest_idx = np.argmax(distances)
                perturbation = np.random.randn(n_features) * 0.01
                self.centers[k] = source_data[farthest_idx] + perturbation
        
        # 重新计算隶属度
        dist_sq = np.zeros((self.n_clusters, n_samples))
        for k in range(self.n_clusters):
            diff = X - self.centers[k, :]
            dist_sq[k, :] = np.sum(self.W * (diff ** 2), axis=1)
        dist_sq = np.clip(dist_sq, 1e-20, None)
        
        exponent = 1.0 / (current_m - 1.0)
        inv_dist_pow = dist_sq ** (-exponent)
        sum_inv = np.sum(inv_dist_pow, axis=0, keepdims=True)
        self.U = inv_dist_pow / (sum_inv + 1e-20)
        self.U = np.clip(self.U, 1e-10, 1.0 - 1e-10)
        return len(degenerate_clusters)
    
    def _compute_adaptive_b(self, X, y_train=None):
        """
        自适应计算典型性系数 b
        
        根据数据特征自动调整 b 值：
        1. 类别重叠度高 → b 小（减少典型性干扰，让FCM隶属度主导）
        2. 高维数据 → b 适度（典型性帮助区分冗余特征噪声）
        3. 不平衡数据 → b 小（防止小类被典型性吞掉）
        
        核心公式：b_adaptive = b_base × overlap_factor × balance_factor × dim_factor
        
        参数:
            X (ndarray): 输入数据，形状 (n_samples, n_features)
            y_train (ndarray, optional): 训练标签
        
        返回:
            b_adaptive (float): 自适应的 b 值
        """
        n_samples, n_features = X.shape
        
        # 基准 b 值（用户设定的作为起点）
        b_base = self.b
        
        if y_train is None:
            return b_base
        
        classes = np.unique(y_train)
        n_classes = len(classes)
        
        # ---- 1. 类间分离度 (overlap factor) ----
        # 用类间距离/类内散度的比值衡量分离程度
        class_means = np.zeros((n_classes, n_features))
        class_stds = np.zeros(n_classes)
        class_counts = np.zeros(n_classes)
        for ci, c in enumerate(classes):
            mask = (y_train == c)
            class_data = X[mask]
            class_means[ci] = np.mean(class_data, axis=0)
            class_stds[ci] = np.mean(np.std(class_data, axis=0)) + 1e-10
            class_counts[ci] = np.sum(mask)
        
        # 平均类间距离
        inter_dists = []
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                inter_dists.append(np.linalg.norm(class_means[i] - class_means[j]))
        avg_inter_dist = np.mean(inter_dists) if inter_dists else 1.0
        avg_intra_std = np.mean(class_stds)
        
        # 分离比：越大说明类别越分离
        separation_ratio = avg_inter_dist / (avg_intra_std + 1e-10)
        
        # 分离度映射：只缩小不放大（基础 b 已是经验上限）
        if separation_ratio > 3.0:
            overlap_factor = 1.0    # 类别分离良好，保持基础 b
        elif separation_ratio > 2.0:
            overlap_factor = 0.8    # 较好分离
        elif separation_ratio > 1.0:
            overlap_factor = 0.5    # 有重叠，缩小 b
        else:
            overlap_factor = 0.1    # 严重重叠（如Haberman），大幅缩小 b
        
        # ---- 2. 平衡度 (balance factor) ----
        # 用类别样本数的变异系数衡量不平衡程度
        balance_cv = np.std(class_counts) / (np.mean(class_counts) + 1e-10)
        # 不平衡时缩小 b 防止小类被吞
        if balance_cv > 0.6:
            balance_factor = 0.3    # 严重不平衡，大幅缩小b
        elif balance_cv > 0.3:
            balance_factor = 0.6    # 中度不平衡
        else:
            balance_factor = 1.0    # 基本平衡
        
        # ---- 3. 维度因子 (dim factor) ----
        # 高维时典型性可能引入更多噪声，应缩小 b
        if n_features > 15:
            dim_factor = 0.8        # 高维缩小 b，减少典型性噪声
        elif n_features <= 5:
            dim_factor = 0.9        # 低维也适度缩小
        else:
            dim_factor = 1.0        # 中等维度保持
        
        # 综合计算
        b_adaptive = b_base * overlap_factor * balance_factor * dim_factor
        
        # 约束范围 [0.001, 1.0]
        b_adaptive = np.clip(b_adaptive, 0.001, 1.0)
        
        return b_adaptive
    
    def fit(
        self,
        X,
        y_train=None,
        gbpa_empty_mass=None,
        init_weights=None,
        init_centers=None,
        init_U=None,
        init_T=None,
        sample_weights=None
    ):
        """
        拟合 FWPFCM 模型
        
        执行 FWPFCM 算法的主流程:
        1. 自适应计算 b 参数（可选）
        2. 初始化特征权重（可选使用 GBPA 引导）
        3. 初始化聚类参数
        4. FCM 热身阶段（获取稳定初始值）
        5. 迭代优化（更新中心、隶属度、典型性、权重）
        6. 获取硬聚类标签
        
        参数:
            X (ndarray): 输入数据，形状 (n_samples, n_features)
            y_train (ndarray, optional): 训练标签，用于 GBPA 初始化
            gbpa_empty_mass (ndarray, optional): GBPA 空集质量，用于初始化
            init_weights (ndarray, optional): 预计算的初始权重
        
        返回:
            self: 返回自身，支持链式调用
        """
        # 样本权重（w_i）：可由外部提供；若未提供则默认为全 1
        n_samples = X.shape[0]
        if sample_weights is not None:
            w = np.asarray(sample_weights, dtype=float).reshape(-1)
            if len(w) != n_samples:
                raise ValueError("sample_weights 长度必须与样本数一致")
            self.sample_weights = np.clip(w, 1e-6, None)
        elif gbpa_empty_mass is not None and len(np.asarray(gbpa_empty_mass).reshape(-1)) == n_samples:
            # 若提供 m(∅)，则默认用 1-m(∅) 作为样本可靠性权重
            m0 = np.clip(np.asarray(gbpa_empty_mass, dtype=float).reshape(-1), 0.0, 1.0)
            self.sample_weights = np.clip(1.0 - m0, 0.05, 1.0)
        else:
            self.sample_weights = np.ones(n_samples, dtype=float)
        # 自适应计算 b 参数
        if y_train is not None:
            old_b = self.b
            self.b = self._compute_adaptive_b(X, y_train)
            if abs(self.b - old_b) > 1e-6:
                print(f"   自适应 b: {old_b:.4f} → {self.b:.4f}")
        
        # 确定初始权重
        if init_weights is not None:
            print(f"   使用提供的特征权重初始化")
        elif y_train is not None and gbpa_empty_mass is not None:
            if len(y_train) == len(X):
                init_weights = self._initialize_weights_gbpa(X, y_train, gbpa_empty_mass)
                print(f"   使用 GBPA 引导的特征权重初始化")
            else:
                print(f"   警告：y_train 长度与 X 不匹配，使用均匀权重初始化")
        elif y_train is not None and gbpa_empty_mass is None:
            print("   警告：缺少 gbpa_empty_mass，已回退到均匀权重初始化")
        
        # 多次重启，选择最优结果
        best_J = np.inf
        best_centers = None
        best_U = None
        best_T = None
        best_W = None
        best_labels = None
        best_n_iter = 0
        best_J_history = []
        best_weight_monitor = None
        best_fix_stats = None
        
        n_init = self.n_init if self.n_init > 1 else 1
        
        for init_run in range(n_init):
            # 设置每次重启的随机种子（更紧凑的间隔）
            if self.random_state is not None:
                current_seed = self.random_state + init_run * 100
            else:
                current_seed = None
            
            old_seed = self.random_state
            self.random_state = current_seed
            
            # 初始化参数
            self._initialize_parameters(
                X,
                init_weights,
                init_centers=init_centers,
                init_U=init_U,
                init_T=init_T
            )
            self.J_history = []
            self.weight_monitor = {'entropy': [], 'norm_entropy': [], 'collapse_events': 0}
            self.degenerate_fix_stats = {'checks': 0, 'triggered': 0, 'clusters_fixed': 0, 'trigger_rate': 0.0}
            
            self.random_state = old_seed
            
            # FCM 热身阶段
            if self.warmup_iter > 0:
                self._run_fcm_warmup(X)
                # 热身后初始化典型性
                n_samples = X.shape[0]
                for k in range(self.n_clusters):
                    diff = X - self.centers[k, :]
                    dist_sq = np.sum(self.W * (diff ** 2), axis=1)
                    uk = self.U[k, :] ** self.m
                    gamma_k = np.sum(uk * dist_sq) / (np.sum(uk) + 1e-10) + 1e-10
                    self.T[k, :] = 1 / (1 + (self.b * dist_sq / gamma_k) ** (1 / (self.eta - 1 + 1e-10)))
                    self.T[k, :] = np.clip(self.T[k, :], 1e-10, 1 - 1e-10)
            
            # 迭代优化
            for iteration in range(self.max_iter):
                old_centers = self.centers.copy()
                
                # 模糊指数线性退火（文档与实现已统一为线性）
                if self.anneal_m:
                    m_start = min(self.m + 0.5, 3.0)
                    progress = min(iteration / (self.max_iter * 0.5), 1.0)
                    current_m = m_start - (m_start - self.m) * progress
                    current_eta = current_m
                else:
                    current_m = self.m
                    current_eta = self.eta
                
                # 更新步骤
                self._update_centers(X, current_m)
                self._update_membership(X, current_m)
                self._update_typicality(X, current_eta)
                self._update_weights(X, current_m)
                
                # 簇退化检测与修复（增强频率）
                # 前30次迭代更频繁（每3次），之后每5次
                check_interval = 3 if iteration < 30 else 5
                if self.enable_degenerate_fix and iteration > 0 and iteration % check_interval == 0:
                    self.degenerate_fix_stats['checks'] += 1
                    fixed_count = self._fix_degenerate_clusters(X, current_m)
                    if fixed_count > 0:
                        self.degenerate_fix_stats['triggered'] += 1
                        self.degenerate_fix_stats['clusters_fixed'] += fixed_count
                
                # 计算目标函数
                J = self._compute_objective(X)
                self.J_history.append(J)
                
                # 检查收敛
                center_shift = np.max(np.abs(self.centers - old_centers))
                
                if n_init == 1 and iteration % 10 == 0:
                    print(f"   迭代 {iteration}: J={J:.4f}, shift={center_shift:.6f}")
                
                if center_shift < self.tol:
                    if n_init == 1:
                        print(f"   在迭代 {iteration} 收敛")
                    break
            
            current_n_iter = iteration + 1
            final_J = self.J_history[-1] if self.J_history else np.inf
            
            if n_init > 1:
                print(f"   重启 {init_run+1}/{n_init}: J={final_J:.4f}, 迭代={current_n_iter}")
            
            # 保留最优结果
            if final_J < best_J:
                best_J = final_J
                best_centers = self.centers.copy()
                best_U = self.U.copy()
                best_T = self.T.copy()
                best_W = self.W.copy()
                best_n_iter = current_n_iter
                best_J_history = self.J_history.copy()
                best_weight_monitor = {
                    'entropy': self.weight_monitor['entropy'].copy(),
                    'norm_entropy': self.weight_monitor['norm_entropy'].copy(),
                    'collapse_events': self.weight_monitor['collapse_events']
                }
                best_fix_stats = self.degenerate_fix_stats.copy()
        
        # 恢复最优结果
        self.centers = best_centers
        self.U = best_U
        self.T = best_T
        self.W = best_W
        self.n_iter = best_n_iter
        self.J_history = best_J_history
        if best_weight_monitor is not None:
            self.weight_monitor = best_weight_monitor
        if best_fix_stats is not None:
            self.degenerate_fix_stats = best_fix_stats
            checks = max(1, self.degenerate_fix_stats['checks'])
            self.degenerate_fix_stats['trigger_rate'] = self.degenerate_fix_stats['triggered'] / checks
        
        if n_init > 1:
            print(f"   最优 J={best_J:.4f}")
        
        # 获取硬聚类标签（取隶属度最大的簇）
        self.labels = np.argmax(self.U, axis=0)
        
        return self
    
    def predict(self, X):
        """
        预测样本的聚类标签
        
        使用完整的隶属度计算（与训练一致），取最大隶属度的簇。
        
        参数:
            X (ndarray): 输入数据，形状 (n_samples, n_features)
        
        返回:
            labels (ndarray): 聚类标签，形状 (n_samples,)
        
        异常:
            ValueError: 如果模型尚未拟合
        """
        if self.centers is None:
            raise ValueError("模型尚未拟合，请先调用 fit()")
        
        n_samples = X.shape[0]
        
        # 计算加权距离平方
        dist_sq = np.zeros((self.n_clusters, n_samples))
        for k in range(self.n_clusters):
            diff = X - self.centers[k, :]
            dist_sq[k, :] = np.sum(self.W * (diff ** 2), axis=1)
        
        dist_sq = np.clip(dist_sq, 1e-20, None)
        
        # 计算隶属度（与训练一致的方式）
        exponent = 1.0 / (self.m - 1.0)
        inv_dist_pow = dist_sq ** (-exponent)
        sum_inv = np.sum(inv_dist_pow, axis=0, keepdims=True)
        U_pred = inv_dist_pow / (sum_inv + 1e-20)
        
        # 返回最大隶属度的簇
        return np.argmax(U_pred, axis=0)
    
    def get_membership(self, X):
        """
        计算样本的隶属度
        
        参数:
            X (ndarray): 输入数据，形状 (n_samples, n_features)
        
        返回:
            membership (ndarray): 隶属度矩阵，形状 (n_samples, n_clusters)
        
        异常:
            ValueError: 如果模型尚未拟合
        """
        if self.centers is None:
            raise ValueError("模型尚未拟合，请先调用 fit()")
        
        n_samples = X.shape[0]
        membership = np.zeros((self.n_clusters, n_samples))
        
        # 计算距离
        distances = np.zeros((self.n_clusters, n_samples))
        for k in range(self.n_clusters):
            diff = X - self.centers[k, :]
            distances[k, :] = np.sqrt(np.sum(self.W * (diff ** 2), axis=1))
        
        distances = np.clip(distances, 1e-10, None)
        
        # 计算隶属度
        for i in range(n_samples):
            for k in range(self.n_clusters):
                denominator = 0
                for j in range(self.n_clusters):
                    ratio = distances[k, i] / distances[j, i]
                    denominator += ratio ** (2 / (self.m - 1))
                membership[k, i] = 1 / denominator
        
        return membership.T


if __name__ == '__main__':
    # 简单测试
    from sklearn.datasets import make_blobs
    from sklearn.metrics import adjusted_rand_score
    
    print("=" * 60)
    print("FWPFCM 模块测试")
    print("=" * 60)
    
    # 生成测试数据
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=2, 
                           cluster_std=0.8, random_state=42)
    
    # 创建并训练模型
    print("\n[1] 训练 FWPFCM 模型...")
    model = FWPFCM(n_clusters=4, m=2.0, random_state=42)
    model.fit(X)
    
    # 评估
    ari = adjusted_rand_score(y_true, model.labels)
    print(f"\n[2] 评估结果:")
    print(f"   调整兰德指数 (ARI): {ari:.4f}")
    print(f"   特征权重：{model.W}")
    print(f"   迭代次数：{model.n_iter}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
