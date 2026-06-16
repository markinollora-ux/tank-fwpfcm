# -*- coding: utf-8 -*-
"""
RL-TANK 预处理模块（进阶版）

定义：
- TANK 视为“自监督 + 强化学习”的样本级决策器
- 结合 DBSCAN 先验噪声标签与邻域拓扑特征进行动作选择

动作空间：
0 = keep（保持原样）
1 = denoise（邻域平滑）
2 = emphasize_unknown（增强未知样本可分性）
"""

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


class RLTANK:
    """
    进阶 RL-TANK：
    - 自监督阶段：PCA + KMeans 伪标签 + 邻域一致性特征
    - 强化阶段：Double Q-learning + epsilon 衰减 + 不确定性优先采样
    """

    def __init__(
        self,
        min_samples=5,
        k_neighbors=12,
        n_state_bins=6,
        episodes=8,
        alpha=0.2,
        gamma=0.9,
        epsilon=0.18,
        epsilon_min=0.04,
        epsilon_decay=0.95,
        use_double_q=True,
        use_priority_sampling=True,
        use_confidence_scaling=True,
        adaptive_enable=True,
        gate_consistency_max=0.83,
        gate_noise_max=0.16,
        gate_min_features=5,
        gate_max_features=20,
        gate_max_samples=2000,
        priority_noise_bonus=0.10,
        priority_head_ratio=0.55,
        denoise_base=0.42,
        denoise_conf_gain=0.20,
        unknown_base=0.22,
        unknown_conf_gain=0.16,
        random_state=42,
    ):
        self.min_samples = min_samples
        self.k_neighbors = k_neighbors
        self.n_state_bins = n_state_bins
        self.episodes = episodes
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.use_double_q = use_double_q
        self.use_priority_sampling = use_priority_sampling
        self.use_confidence_scaling = use_confidence_scaling
        self.adaptive_enable = adaptive_enable
        self.gate_consistency_max = gate_consistency_max
        self.gate_noise_max = gate_noise_max
        self.gate_min_features = gate_min_features
        self.gate_max_features = gate_max_features
        self.gate_max_samples = gate_max_samples
        self.priority_noise_bonus = priority_noise_bonus
        self.priority_head_ratio = priority_head_ratio
        self.denoise_base = denoise_base
        self.denoise_conf_gain = denoise_conf_gain
        self.unknown_base = unknown_base
        self.unknown_conf_gain = unknown_conf_gain
        self.random_state = random_state

        self.pca_ = None
        self.kmeans_ = None
        self.nn_ = None
        self.dbscan_ = None
        self.dbscan_labels_ = None
        self.X_train_ = None
        self.Z_train_ = None
        self.pseudo_labels_train_ = None
        self.consistency_ref_ = None
        self.uncertainty_ref_ = None
        self.q_table_ = None
        self.q_table_b_ = None
        # 状态空间：density_bin x uncertainty_bin x noise_flag(0/1)
        self.state_size_ = n_state_bins * n_state_bins * 2
        self.training_stats_ = {
            "action_counts": [0, 0, 0],
            "epsilon_last": epsilon,
        }
        self.enable_transform_ = True

    def _to_state_idx(self, density_score, uncertainty_score, noise_flag):
        # density_score / uncertainty_score in [0,1]
        b = self.n_state_bins
        d_bin = int(np.clip(np.floor(density_score * b), 0, b - 1))
        u_bin = int(np.clip(np.floor(uncertainty_score * b), 0, b - 1))
        n_bin = 1 if noise_flag else 0
        return (n_bin * b + d_bin) * b + u_bin

    def _estimate_eps(self, Z):
        n = Z.shape[0]
        k = max(2, min(self.min_samples, n - 1))
        nn = NearestNeighbors(n_neighbors=k + 1)
        nn.fit(Z)
        dists, _ = nn.kneighbors(Z)
        return float(max(np.median(dists[:, -1]) * 1.5, 1e-6))

    def _compute_self_supervised_features(self, Z, query_labels, neighbor_labels):
        """
        计算自监督特征：
        - density_score: 邻域密度（距离越小密度越高）
        - consistency: 邻域伪标签一致性
        - uncertainty: 1-consistency 与 kNN 距离融合
        """
        dists, idx = self.nn_.kneighbors(Z)
        # 排除自己（第一列）
        d_nei = dists[:, 1:]
        i_nei = idx[:, 1:]

        mean_knn_dist = np.mean(d_nei, axis=1)
        # 小距离 -> 高密度
        density_score = 1.0 - (mean_knn_dist - np.min(mean_knn_dist)) / (np.ptp(mean_knn_dist) + 1e-10)
        density_score = np.clip(density_score, 0.0, 1.0)

        nei_labels = neighbor_labels[i_nei]
        consistency = np.mean(nei_labels == query_labels[:, None], axis=1)
        consistency = np.clip(consistency, 0.0, 1.0)

        # 不确定度融合：邻域不一致 + 距离分量
        dist_component = (mean_knn_dist - np.min(mean_knn_dist)) / (np.ptp(mean_knn_dist) + 1e-10)
        uncertainty = 0.65 * (1.0 - consistency) + 0.35 * dist_component
        uncertainty = np.clip(uncertainty, 0.0, 1.0)

        return density_score, consistency, uncertainty, dists, idx

    def _action_reward(self, action, consistency, uncertainty, dbscan_label):
        # 自监督奖励：动作与局部结构匹配则奖励更高
        if action == 0:  # keep
            reward = 0.85 * consistency - 0.55 * uncertainty
        elif action == 1:  # denoise
            reward = 0.55 * (1.0 - consistency) + 0.35 * uncertainty
        else:  # emphasize_unknown
            reward = 1.05 * uncertainty - 0.75 * consistency

        # DBSCAN 先验：噪声点更鼓励 unknown 动作；核心点鼓励 keep
        if dbscan_label == -1:
            reward += 0.35 if action == 2 else -0.05
        else:
            reward += 0.15 if action == 0 else 0.0
        return float(reward)

    def _prioritized_indices(self, uncertainty, dbscan_labels):
        # 优先采样：高不确定 + DBSCAN 噪声优先
        priority = uncertainty + self.priority_noise_bonus * (dbscan_labels == -1).astype(float)
        return np.argsort(-priority)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.X_train_ = X

        # 自监督表征（无需标签）
        n_comp = min(max(2, d // 2), d, 10)
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        Z = self.pca_.fit_transform(X)
        self.Z_train_ = Z

        # 伪标签（自监督任务）
        k_pseudo = min(max(2, int(np.sqrt(max(n, 4) / 2))), 8)
        self.kmeans_ = KMeans(n_clusters=k_pseudo, random_state=self.random_state, n_init=10)
        pseudo_labels = self.kmeans_.fit_predict(Z)
        self.pseudo_labels_train_ = pseudo_labels.copy()

        # 邻域拓扑
        k = max(3, min(self.k_neighbors, n))
        self.nn_ = NearestNeighbors(n_neighbors=k)
        self.nn_.fit(Z)

        # DBSCAN 先验
        eps = self._estimate_eps(Z)
        self.dbscan_ = DBSCAN(eps=eps, min_samples=self.min_samples)
        self.dbscan_labels_ = self.dbscan_.fit_predict(Z)

        density, consistency, uncertainty, _, _ = self._compute_self_supervised_features(
            Z, query_labels=pseudo_labels, neighbor_labels=pseudo_labels
        )
        self.consistency_ref_ = consistency
        self.uncertainty_ref_ = uncertainty
        noise_ratio = float(np.mean(self.dbscan_labels_ == -1))
        cons_mean = float(np.mean(consistency))

        # 自适应启用：仅在“存在可学习空间”的数据分布上开启 RL 变换，避免对简单/超大样本集过处理
        if self.adaptive_enable:
            self.enable_transform_ = (
                (d >= self.gate_min_features)
                and (d <= self.gate_max_features)
                and (n <= self.gate_max_samples)
                and (noise_ratio <= self.gate_noise_max)
                and (cons_mean <= self.gate_consistency_max)
            )
        else:
            self.enable_transform_ = True
        self.training_stats_["noise_ratio"] = noise_ratio
        self.training_stats_["cons_mean"] = cons_mean
        self.training_stats_["adaptive_enabled"] = bool(self.enable_transform_)

        if not self.enable_transform_:
            # 保留拟合器用于 transform 接口一致性，但不进行 RL 学习
            self.q_table_ = np.zeros((self.state_size_, 3), dtype=float)
            self.q_table_b_ = np.zeros((self.state_size_, 3), dtype=float)
            return self

        # Double Q-learning
        rng = np.random.default_rng(self.random_state)
        self.q_table_ = np.zeros((self.state_size_, 3), dtype=float)
        self.q_table_b_ = np.zeros((self.state_size_, 3), dtype=float)
        sorted_ids = self._prioritized_indices(uncertainty, self.dbscan_labels_)
        eps_t = self.epsilon
        self.training_stats_["action_counts"] = [0, 0, 0]

        for _ in range(self.episodes):
            if self.use_priority_sampling:
                # 高优先样本在前，尾部打乱增强探索
                split = max(10, int(self.priority_head_ratio * n))
                head = sorted_ids[:split]
                tail = sorted_ids[split:].copy()
                rng.shuffle(tail)
                train_order = np.concatenate([head, tail])
            else:
                train_order = np.arange(n)
                rng.shuffle(train_order)

            for i in train_order:
                s = self._to_state_idx(density[i], uncertainty[i], self.dbscan_labels_[i] == -1)
                q_sum = self.q_table_[s] + self.q_table_b_[s]
                if rng.random() < eps_t:
                    a = int(rng.integers(0, 3))
                else:
                    a = int(np.argmax(q_sum))
                self.training_stats_["action_counts"][a] += 1

                # 轻量 one-step MDP
                r = self._action_reward(a, consistency[i], uncertainty[i], self.dbscan_labels_[i])
                s_next = s

                # Double Q-learning 或 单 Q-learning
                if self.use_double_q and rng.random() < 0.5:
                    a_next = int(np.argmax(self.q_table_[s_next]))
                    td_target = r + self.gamma * self.q_table_b_[s_next, a_next]
                    self.q_table_[s, a] += self.alpha * (td_target - self.q_table_[s, a])
                elif self.use_double_q:
                    a_next = int(np.argmax(self.q_table_b_[s_next]))
                    td_target = r + self.gamma * self.q_table_[s_next, a_next]
                    self.q_table_b_[s, a] += self.alpha * (td_target - self.q_table_b_[s, a])
                else:
                    best_next = np.max(self.q_table_[s_next])
                    td_target = r + self.gamma * best_next
                    self.q_table_[s, a] += self.alpha * (td_target - self.q_table_[s, a])

            eps_t = max(self.epsilon_min, eps_t * self.epsilon_decay)

        self.training_stats_["epsilon_last"] = eps_t
        return self

    def transform(self, X):
        if self.q_table_ is None or self.q_table_b_ is None:
            raise ValueError("请先调用 fit()")

        X = np.asarray(X, dtype=float)
        if not self.enable_transform_:
            return X.copy(), np.zeros(X.shape[0], dtype=int)

        Z = self.pca_.transform(X)
        pseudo_labels = self.kmeans_.predict(Z)
        density, _, uncertainty, dists, idx = self._compute_self_supervised_features(
            Z, query_labels=pseudo_labels, neighbor_labels=self.pseudo_labels_train_
        )

        # 邻域均值（在训练集拓扑上）
        nei_idx = idx[:, 1:]
        neigh_mean = np.mean(self.X_train_[nei_idx], axis=1)
        kdist = dists[:, -1]
        kdist_thr = float(np.percentile(kdist, 85))

        X_out = X.copy()
        actions = np.zeros(X.shape[0], dtype=int)
        for i in range(X.shape[0]):
            # 测试阶段噪声先验：使用 k-distance 粗判噪声样本
            noise_like = bool(kdist[i] > kdist_thr)
            s = self._to_state_idx(density[i], uncertainty[i], noise_like)
            q_sum = self.q_table_[s] + self.q_table_b_[s]
            a = int(np.argmax(q_sum))
            actions[i] = a

            # 动作置信度（前两动作 Q 间隔）用于自适应调整幅度
            q_sorted = np.sort(q_sum)
            conf = float(np.clip(q_sorted[-1] - q_sorted[-2] if q_sorted.size > 1 else 0.0, 0.0, 1.0))
            conf = conf if self.use_confidence_scaling else 0.0

            if a == 1:
                # denoise：向邻域均值靠拢（高置信时更强）
                w = self.denoise_base + self.denoise_conf_gain * conf
                X_out[i] = (1.0 - w) * X_out[i] + w * neigh_mean[i]
            elif a == 2:
                # unknown emphasis：沿“远离邻域均值”的方向自适应放大
                direction = X_out[i] - neigh_mean[i]
                scale = self.unknown_base + self.unknown_conf_gain * conf
                X_out[i] = X_out[i] + scale * direction
            # a == 0 keep: 不处理

        return X_out, actions

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

