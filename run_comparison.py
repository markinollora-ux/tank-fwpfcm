import sys
import os
import io
import json
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import copy
import warnings
warnings.filterwarnings('ignore')

# UTF-8输出（Windows兼容）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# 导入本项目模块
from data_loader import DataLoader, get_project_root
from german_tank import RLTANK
from pipeline import GETPipeline

PROJECT_ROOT = get_project_root()
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# 各数据集对应的数据文件名（用于启动前检查）
REQUIRED_DATA_FILES = [
    "iris.data",
    "glass.data",
    "seeds.txt",
    "haberman.data",
    "wdbc.data",
    "Robot.data",
    "knowledge.csv",
]


def check_data_directory(data_dir):
    """启动前检查 data 目录与文件是否齐全。"""
    data_dir = os.path.normpath(data_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            "数据目录不存在: {}\n请将 UCI 数据文件放到: {}".format(
                data_dir, os.path.join(PROJECT_ROOT, "data")
            )
        )
    missing = [f for f in REQUIRED_DATA_FILES if not os.path.isfile(os.path.join(data_dir, f))]
    if missing:
        raise FileNotFoundError(
            "数据目录 {} 缺少文件: {}\n完整列表见 run_comparison.REQUIRED_DATA_FILES".format(
                data_dir, ", ".join(missing)
            )
        )
    return data_dir


SCRIPT_CONFIG = {
    # 对比方法：True=运行，False=跳过
    "methods": {
        "KMeans": True,
        "FCM": True,
        "PFCM": True,
        "FWFCM": True,
        "FWPFCM": True,
        "TANK+GET-FWPFCM": True,
        "FCM+FGS": True,
    },
    # 数据集："all" / "Iris,Seeds" / ["Iris", "Seeds"]
    "datasets": "all",
    # 每个数据集重复运行次数
    "n_runs": 10,
    # 训练/测试划分比例（测试集占比）
    "test_ratio": 0.3,
}

# 全部数据集（名称, DataLoader 方法名）
ALL_DATASET_CONFIGS = [
    ("Iris", "load_iris"),
    ("Glass", "load_glass"),
    ("Seeds", "load_seeds"),
    ("Haberman", "load_haberman"),
    ("WDBC", "load_wdbc"),
    ("Robot", "load_robot"),
    ("Knowledge", "load_knowledge"),
]

# 需要实际训练运行的方法（不含附件3）
RUNNABLE_METHOD_NAMES = [
    "KMeans",
    "FCM",
    "PFCM",
    "FWFCM",
    "FWPFCM",
    "TANK+GET-FWPFCM",
]

# 本文完整方法：German-TANK 前处理 + GET(FWPFCM)
PROPOSED_METHOD_NAME = "TANK+GET-FWPFCM"
APPENDIX3_METHOD_NAME = "FCM+FGS(附件3)"


def resolve_script_config(config=None):
    """解析 SCRIPT_CONFIG，返回启用的方法与数据集列表。"""
    cfg = config or SCRIPT_CONFIG

    enabled_run = [
        name for name in RUNNABLE_METHOD_NAMES
        if cfg.get("methods", {}).get(name, False)
    ]
    if not enabled_run:
        raise ValueError(
            "SCRIPT_CONFIG['methods'] 至少需要启用一种可运行方法: "
            + ", ".join(RUNNABLE_METHOD_NAMES)
        )

    include_appendix3 = cfg.get("methods", {}).get(APPENDIX3_METHOD_NAME, False)
    all_method_names = enabled_run + ([APPENDIX3_METHOD_NAME] if include_appendix3 else [])

    datasets_cfg = cfg.get("datasets", "all")
    if isinstance(datasets_cfg, str) and datasets_cfg.lower() == "all":
        dataset_configs = list(ALL_DATASET_CONFIGS)
    else:
        if isinstance(datasets_cfg, str):
            selected = {x.strip() for x in datasets_cfg.split(",") if x.strip()}
        else:
            selected = {str(x).strip() for x in datasets_cfg}
        dataset_configs = [
            (name, load_func) for name, load_func in ALL_DATASET_CONFIGS
            if name in selected
        ]
        if not dataset_configs:
            raise ValueError(
                "未匹配到任何数据集，请检查 datasets=" + repr(datasets_cfg)
            )

    return {
        "enabled_run_methods": enabled_run,
        "all_method_names": all_method_names,
        "include_appendix3": include_appendix3,
        "dataset_configs": dataset_configs,
        "n_runs": int(cfg.get("n_runs", 10)),
        "test_ratio": float(cfg.get("test_ratio", 0.3)),
    }


class FCMBaseline:
    """标准FCM聚类（基于附件3的my_fcm实现）"""
    
    def __init__(self, n_clusters=3, m=2.0, max_iter=100, tol=1e-5, random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centers = None
        self.U = None
        self.labels = None
    
    def fit(self, X):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        N, D = X.shape
        
        if self.n_clusters == 1:
            self.centers = np.mean(X, axis=0, keepdims=True)
            self.labels = np.zeros(N, dtype=int)
            return self
        
        # K-Means++风格初始化
        rand_indices = np.random.choice(N, self.n_clusters, replace=False)
        self.centers = X[rand_indices].copy()
        
        # 初始化隶属度
        dists = np.zeros((self.n_clusters, N))
        for c in range(self.n_clusters):
            dists[c] = np.sum((X - self.centers[c]) ** 2, axis=1)
        dists = np.fmax(dists, 1e-10)
        inv_dists = dists ** (-1.0 / (self.m - 1))
        sum_inv = np.sum(inv_dists, axis=0)
        self.U = inv_dists / (sum_inv + 1e-10)
        
        J_old = float('inf')
        for iteration in range(self.max_iter):
            Um = self.U ** self.m
            sum_Um = np.sum(Um, axis=1)
            sum_Um[sum_Um == 0] = 1e-10
            self.centers = (Um @ X) / sum_Um[:, None]
            
            dists = np.zeros((self.n_clusters, N))
            for c in range(self.n_clusters):
                dists[c] = np.sum((X - self.centers[c]) ** 2, axis=1)
            
            J = np.sum(Um * dists)
            if np.isnan(J):
                break
            if abs(J - J_old) < self.tol:
                break
            J_old = J
            
            dists = np.fmax(dists, 1e-10)
            inv_dists = dists ** (-1.0 / (self.m - 1))
            sum_inv = np.sum(inv_dists, axis=0)
            self.U = inv_dists / (sum_inv + 1e-10)
        
        self.labels = np.argmax(self.U, axis=0)
        return self
    
    def predict(self, X):
        dists = np.zeros((self.n_clusters, X.shape[0]))
        for c in range(self.n_clusters):
            dists[c] = np.sum((X - self.centers[c]) ** 2, axis=1)
        dists = np.fmax(dists, 1e-10)
        inv_dists = dists ** (-1.0 / (self.m - 1))
        sum_inv = np.sum(inv_dists, axis=0)
        U = inv_dists / (sum_inv + 1e-10)
        return np.argmax(U, axis=0)


class PFCMBaseline:
    """PFCM聚类（基于附件3的PFCM_Module，向量化优化版）"""
    
    def __init__(self, n_clusters=3, m=2.0, eta=2.0, a=1.0, b=2.0,
                 max_iter=100, tol=1e-6, random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.eta = eta
        self.a = a
        self.b = b
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centers = None
        self.U = None
        self.T = None
        self.gamma = None
        self.labels = None
    
    def _compute_membership(self, distances):
        """向量化隶属度计算: u_ik = 1/Σ(d_ik/d_jk)^(2/(m-1))"""
        distances = np.fmax(distances, np.finfo(np.float64).eps)
        # distances shape: (N, n_clusters)
        power = 2.0 / (self.m - 1)
        # inv_dists shape: (N, n_clusters)
        inv_dists = distances ** (-power)
        sum_inv = np.sum(inv_dists, axis=1, keepdims=True)
        U = (inv_dists / (sum_inv + 1e-10)).T  # (n_clusters, N)
        return U
    
    def fit(self, X):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        N, D = X.shape
        
        # 初始化
        rand_indices = np.random.choice(N, self.n_clusters, replace=False)
        self.centers = X[rand_indices].copy()
        distances = cdist(X, self.centers)
        self.U = self._compute_membership(distances)
        
        # FCM预热
        for _ in range(10):
            for i in range(self.n_clusters):
                weights = self.U[i] ** self.m
                denom = np.sum(weights)
                if denom > 0:
                    self.centers[i] = np.sum(weights[:, None] * X, axis=0) / denom
                else:
                    self.centers[i] = X[np.random.randint(0, N)]
            distances = cdist(X, self.centers)
            self.U = self._compute_membership(distances)
        
        # 初始化gamma和T
        distances = cdist(X, self.centers)
        self.gamma = np.zeros(self.n_clusters)
        for i in range(self.n_clusters):
            u_m = self.U[i] ** self.m
            den = np.sum(u_m)
            self.gamma[i] = np.sum(u_m * (distances[:, i] ** 2)) / den if den > 0 else 1.0
        
        expo_t = 1.0 / (self.eta - 1)
        self.T = np.zeros((self.n_clusters, N))
        for i in range(self.n_clusters):
            ratio = np.fmax((self.b * (distances[:, i] ** 2)) / max(self.gamma[i], 1e-10), 0.0)
            self.T[i] = 1.0 / (1.0 + ratio ** expo_t)
        
        # 主迭代
        for iteration in range(self.max_iter):
            U_old = self.U.copy()
            
            # 更新中心
            for i in range(self.n_clusters):
                weights = self.a * (self.U[i] ** self.m) + self.b * (self.T[i] ** self.eta)
                w_sum = np.sum(weights)
                if w_sum > 0:
                    self.centers[i] = np.sum(weights[:, None] * X, axis=0) / w_sum
                else:
                    self.centers[i] = X[np.random.randint(0, N)]
            
            distances = cdist(X, self.centers)
            self.U = self._compute_membership(distances)
            
            # 更新gamma
            for i in range(self.n_clusters):
                u_m = self.U[i] ** self.m
                den = np.sum(u_m)
                self.gamma[i] = np.sum(u_m * (distances[:, i] ** 2)) / den if den > 0 else 1.0
            
            # 更新典型度
            for i in range(self.n_clusters):
                ratio = np.fmax((self.b * (distances[:, i] ** 2)) / max(self.gamma[i], 1e-10), 0.0)
                self.T[i] = 1.0 / (1.0 + ratio ** expo_t)
            
            if np.linalg.norm(self.U - U_old) < self.tol:
                break
        
        self.labels = np.argmax(self.U, axis=0)
        return self
    
    def predict(self, X):
        distances = cdist(X, self.centers)
        U = self._compute_membership(distances)
        return np.argmax(U, axis=0)


class FWFCMBaseline:
    """特征加权FCM（基于附件3的FeatureWeightedFCM_Module实现）"""
    
    def __init__(self, n_clusters=3, m=None, beta=2.0, max_iter=100, tol=1e-6,
                 random_state=None, adaptive_m=True):
        self.n_clusters = n_clusters
        self.m = m
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.adaptive_m = adaptive_m
        self.centers = None
        self.U = None
        self.W = None
        self.labels = None
    
    def _compute_m_from_data(self, X):
        n_samples, n_features = X.shape
        if n_samples <= 0 or n_features <= 0:
            return 2.0
        sigma = np.std(X, axis=0, ddof=0)
        sigma_mean = float(np.mean(sigma))
        exponent = 1.0 / (n_features + 4.0)
        base = 4.0 / (n_features + 2.0)
        m_value = (base ** exponent) * (sigma_mean / (n_samples ** exponent))
        if not np.isfinite(m_value) or m_value <= 1.0:
            m_value = 1.01
        return float(m_value)
    
    def fit(self, X):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        N, D = X.shape
        
        if self.m is None and self.adaptive_m:
            self.m = self._compute_m_from_data(X)
        elif self.m is None:
            self.m = 2.0
        
        # 初始化
        rand_indices = np.random.choice(N, self.n_clusters, replace=False)
        self.centers = X[rand_indices].copy()
        
        distances = cdist(X, self.centers)
        distances = np.fmax(distances, np.finfo(np.float64).eps)
        inv_dists = distances ** (-1.0 / (self.m - 1))
        sum_inv = np.sum(inv_dists, axis=1, keepdims=True)
        self.U = (inv_dists / sum_inv).T
        
        self.W = np.ones(D) / D
        
        for iteration in range(self.max_iter):
            U_old = self.U.copy()
            
            # 更新中心
            for i in range(self.n_clusters):
                weights = self.U[i] ** self.m
                w_sum = np.sum(weights)
                if w_sum > 0:
                    self.centers[i] = np.sum(weights[:, None] * X, axis=0) / w_sum
                else:
                    self.centers[i] = X[np.random.randint(0, N)]
            
            # 更新特征权重
            if self.n_clusters > 1:
                D_j = np.zeros(D)
                for j in range(D):
                    for i in range(self.n_clusters):
                        D_j[j] += np.sum((self.U[i] ** self.m) * ((X[:, j] - self.centers[i, j]) ** 2))
                D_mean = np.mean(D_j)
                if D_mean > 0:
                    D_j = D_j / D_mean
                D_j = np.fmax(D_j, np.finfo(np.float64).eps)
                
                expo = 1.0 / (self.beta - 1.0)
                for j in range(D):
                    ratios = (D_j[j] / D_j) ** expo
                    den = np.sum(ratios)
                    self.W[j] = 1.0 / den if den > 0 else 1.0 / D
                
                w_sum = np.sum(self.W)
                if w_sum > 0:
                    self.W = self.W / w_sum
            
            # 计算加权距离
            dist2 = np.zeros((self.n_clusters, N))
            for i in range(self.n_clusters):
                diff = X - self.centers[i]
                dist2[i] = np.sum((diff ** 2) * self.W[None, :], axis=1)
            dist2 = np.fmax(dist2, np.finfo(np.float64).eps)
            
            # 更新隶属度
            inv_dists = dist2 ** (-1.0 / (self.m - 1))
            sum_inv = np.sum(inv_dists, axis=0, keepdims=True)
            self.U = inv_dists / (sum_inv + 1e-10)
            
            if np.linalg.norm(self.U - U_old) < self.tol:
                break
        
        self.labels = np.argmax(self.U, axis=0)
        return self
    
    def predict(self, X):
        N = X.shape[0]
        dist2 = np.zeros((self.n_clusters, N))
        for i in range(self.n_clusters):
            diff = X - self.centers[i]
            dist2[i] = np.sum((diff ** 2) * self.W[None, :], axis=1)
        dist2 = np.fmax(dist2, np.finfo(np.float64).eps)
        inv_dists = dist2 ** (-1.0 / (self.m - 1))
        sum_inv = np.sum(inv_dists, axis=0, keepdims=True)
        U = inv_dists / (sum_inv + 1e-10)
        return np.argmax(U, axis=0)


class FWPFCMBaseline:
    """特征加权可能性模糊C均值（基于附件3的FWPFCM_Module实现）"""
    
    def __init__(self, n_clusters=3, m=2.0, eta=2.0, a=1.0, b=2.0, beta=2.0,
                 max_iter=100, tol=1e-6, random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.eta = eta
        self.a = a
        self.b = b
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centers = None
        self.U = None
        self.T = None
        self.W = None
        self.gamma = None
        self.labels = None
    
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        N, D = X.shape
        rng = np.random.default_rng(self.random_state)
        
        # FCM warmup
        idx = rng.choice(N, self.n_clusters, replace=False)
        self.centers = X[idx].copy()
        self.W = np.ones(D) / D
        self.U = np.zeros((self.n_clusters, N))
        
        for _ in range(20):
            dist2 = self._weighted_sq_dist(X)
            power = -1.0 / (self.m - 1.0)
            inv = dist2 ** power
            denom = np.sum(inv, axis=0, keepdims=True)
            self.U = inv / (denom + 1e-12)
            
            for i in range(self.n_clusters):
                weights = self.a * (self.U[i] ** self.m)
                w_sum = np.sum(weights)
                if w_sum > 0:
                    self.centers[i] = np.sum(weights[:, None] * X, axis=0) / w_sum
                else:
                    self.centers[i] = X[rng.integers(0, N)]
        
        # 初始化gamma和T
        dist2 = self._weighted_sq_dist(X)
        self.gamma = np.zeros(self.n_clusters)
        for i in range(self.n_clusters):
            u_m = self.U[i] ** self.m
            den = np.sum(u_m)
            self.gamma[i] = np.sum(u_m * dist2[i]) / den if den > 0 else 1.0
        self.gamma = np.fmax(self.gamma, np.finfo(float).eps)
        
        self.T = np.zeros_like(dist2)
        expo_t = 1.0 / (self.eta - 1.0)
        for i in range(self.n_clusters):
            ratio = (self.b * dist2[i]) / self.gamma[i]
            self.T[i] = 1.0 / (1.0 + np.power(np.fmax(ratio, 0.0), expo_t))
        self.T = np.clip(self.T, 1e-10, 1.0)
        
        # 主迭代
        for it in range(self.max_iter):
            u_old = self.U.copy()
            
            # 更新中心
            for i in range(self.n_clusters):
                weights = self.a * (self.U[i] ** self.m) + self.b * (self.T[i] ** self.eta)
                w_sum = np.sum(weights)
                if w_sum > 0:
                    self.centers[i] = np.sum(weights[:, None] * X, axis=0) / w_sum
                else:
                    self.centers[i] = X[np.random.randint(0, N)]
            
            dist2 = self._weighted_sq_dist(X)
            
            # 更新隶属度
            power = -1.0 / (self.m - 1.0)
            inv = dist2 ** power
            denom = np.sum(inv, axis=0, keepdims=True)
            self.U = inv / (denom + 1e-12)
            
            # 更新gamma
            for i in range(self.n_clusters):
                u_m = self.U[i] ** self.m
                den = np.sum(u_m)
                self.gamma[i] = np.sum(u_m * dist2[i]) / den if den > 0 else 1.0
            self.gamma = np.fmax(self.gamma, np.finfo(float).eps)
            
            # 更新典型度
            for i in range(self.n_clusters):
                ratio = (self.b * dist2[i]) / self.gamma[i]
                self.T[i] = 1.0 / (1.0 + np.power(np.fmax(ratio, 0.0), expo_t))
            self.T = np.clip(self.T, 1e-10, 1.0)
            
            # 更新特征权重
            self.W = self._update_weights(X)
            
            if np.linalg.norm(self.U - u_old) < self.tol:
                break
        
        self.labels = np.argmax(self.U, axis=0)
        return self
    
    def _weighted_sq_dist(self, X):
        dist2 = np.zeros((self.n_clusters, X.shape[0]))
        for i in range(self.n_clusters):
            diff = X - self.centers[i]
            dist2[i] = np.sum((diff * diff) * self.W[None, :], axis=1)
        return np.fmax(dist2, np.finfo(float).eps)
    
    def _update_weights(self, X):
        N, D = X.shape
        D_j = np.zeros(D)
        for j in range(D):
            for i in range(self.n_clusters):
                w_it = self.a * (self.U[i] ** self.m) + self.b * (self.T[i] ** self.eta)
                D_j[j] += np.sum(w_it * ((X[:, j] - self.centers[i, j]) ** 2))
        
        D_j = np.fmax(D_j, np.finfo(float).eps)
        D_mean = np.mean(D_j)
        if D_mean > 0:
            D_j = D_j / D_mean
        
        W = np.zeros(D)
        expo = 1.0 / (self.beta - 1.0)
        for j in range(D):
            ratios = (D_j[j] / D_j) ** expo
            den = np.sum(ratios)
            W[j] = 1.0 / den if den > 0 else 1.0 / D
        
        w_sum = np.sum(W)
        return W / w_sum if w_sum > 0 else np.ones(D) / D
    
    def predict(self, X):
        dist2 = self._weighted_sq_dist(X)
        power = -1.0 / (self.m - 1.0)
        inv = dist2 ** power
        denom = np.sum(inv, axis=0, keepdims=True)
        U = inv / (denom + 1e-12)
        return np.argmax(U, axis=0)


# ============================================================
# 工具函数
# ============================================================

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


def load_appendix3_results():
    """
    加载附件3中FCM+FGS的基线实验结果
    
    附件3路径: ../资料整理/附件3：代码/fcm/{dataset}_top20_k_correct.json
    每个JSON文件包含top-20次运行结果，字段: hungarian_accuracy, m_value, data_split_seed等
    注意：附件3只有ACC（hungarian_accuracy），没有ARI和NMI
    
    返回:
        dict: {dataset_name: {'acc_mean': float, 'acc_std': float, 'n_runs': int}}
    """
    # 附件3的fcm目录（相对于本脚本所在目录）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fcm_dir = os.path.join(script_dir, '..', '资料整理', '附件3：代码', 'fcm')
    
    # 数据集名称映射：我们的名称 -> 附件3的JSON文件名前缀
    dataset_map = {
        'Iris': 'iris',
        'Glass': 'glass',
        'Seeds': 'seeds',
        'Haberman': 'haberman',
        'WDBC': 'wdbc',
        'Robot': 'robot',
        'Knowledge': 'knowledge'
    }
    
    results = {}
    for ds_name, file_prefix in dataset_map.items():
        json_path = os.path.join(fcm_dir, f'{file_prefix}_top20_k_correct.json')
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 提取所有hungarian_accuracy值
                accs = [entry['hungarian_accuracy'] for entry in data 
                        if 'hungarian_accuracy' in entry]
                
                if accs:
                    results[ds_name] = {
                        'acc_mean': np.mean(accs),
                        'acc_std': np.std(accs),
                        'acc_values': accs,
                        'n_runs': len(accs),
                    }
            except Exception as e:
                print(f"  [警告] 读取附件3 {ds_name} 结果失败: {e}")
        else:
            print(f"  [警告] 附件3文件不存在: {json_path}")
    
    return results


def run_kmeans(X_train, X_test, y_test, n_clusters, random_state):
    """运行KMeans并返回测试集指标"""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10, max_iter=300)
    km.fit(X_train)
    preds = km.predict(X_test)
    
    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


def run_fcm(X_train, X_test, y_test, n_clusters, random_state):
    """运行FCM并返回测试集指标"""
    fcm = FCMBaseline(n_clusters=n_clusters, m=2.0, max_iter=200, random_state=random_state)
    fcm.fit(X_train)
    preds = fcm.predict(X_test)
    
    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


def run_pfcm(X_train, X_test, y_test, n_clusters, random_state):
    """运行PFCM并返回测试集指标"""
    pfcm = PFCMBaseline(n_clusters=n_clusters, m=2.0, eta=2.0, a=1.0, b=2.0,
                        max_iter=200, random_state=random_state)
    pfcm.fit(X_train)
    preds = pfcm.predict(X_test)
    
    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


def run_fwfcm(X_train, X_test, y_test, n_clusters, random_state):
    """运行FWFCM并返回测试集指标"""
    fwfcm = FWFCMBaseline(n_clusters=n_clusters, m=None, beta=2.0, max_iter=200,
                          random_state=random_state, adaptive_m=True)
    fwfcm.fit(X_train)
    preds = fwfcm.predict(X_test)
    
    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


def run_fwpfcm(X_train, X_test, y_test, n_clusters, random_state):
    """运行FWPFCM(原始版)并返回测试集指标"""
    fwpfcm = FWPFCMBaseline(n_clusters=n_clusters, m=2.0, eta=2.0, a=1.0, b=2.0,
                            beta=2.0, max_iter=200, random_state=random_state)
    fwpfcm.fit(X_train)
    preds = fwpfcm.predict(X_test)
    
    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


def build_german_tank_config(X_train, random_state):
    """German-TANK 稳定配置（与 run_ablation.py / rl_tank_only 主结果一致）。"""
    return {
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


def apply_german_tank(X_train, X_test, random_state):
    """对 train/test 做 German-TANK 前处理；gate 关闭时等价于恒等变换。"""
    tank = RLTANK(**build_german_tank_config(X_train, random_state))
    X_train_out, _ = tank.fit_transform(X_train)
    X_test_out, _ = tank.transform(X_test)
    return X_train_out, X_test_out


def run_tank_get_fwpfcm(X_train, X_test, y_train, y_test, n_clusters, random_state, dataset_name):
    """运行 TANK+GET-FWPFCM（German-TANK + GET + FWPFCM，本文完整方法）"""
    from experiment_runner import ExperimentRunner

    ds_params = ExperimentRunner.get_dataset_params(dataset_name)

    gbpa_cfg = {'beta': 1.5, 'min_samples': 5, 'epsilon': 1e-10}
    fwpfcm_cfg = {
        'n_clusters': n_clusters,
        'm': ds_params.get('m', 2.0),
        'eta': ds_params.get('eta', 2.0),
        'lambda_w': ds_params.get('lambda_w', 0.05),
        'max_iter': ds_params.get('max_iter', 200),
        'tol': 1e-6,
        'random_state': random_state,
        'n_init': ds_params.get('n_init', 5),
        'weight_method': ds_params.get('weight_method', 'ratio'),
        'anneal_m': ds_params.get('anneal_m', False),
        'a': ds_params.get('a', 1.0),
        'b': ds_params.get('b', 0.01),
        'weight_beta': ds_params.get('weight_beta', 2.0),
        'warmup_iter': ds_params.get('warmup_iter', 15),
        'enable_degenerate_fix': True,
        'enable_entropy_monitor': True,
    }

    import io as _io
    _devnull = _io.StringIO()
    _old_stdout = sys.stdout
    sys.stdout = _devnull
    try:
        X_train_used, X_test_used = apply_german_tank(X_train, X_test, random_state)
        preds = GETPipeline(gbpa_cfg, fwpfcm_cfg).run(
            X_train_used, y_train, X_test_used
        )['test_predictions']
    finally:
        sys.stdout = _old_stdout

    acc = hungarian_accuracy(y_test, preds)
    ari = adjusted_rand_score(y_test, preds)
    nmi = normalized_mutual_info_score(y_test, preds)
    return acc, ari, nmi


# ============================================================
# 主实验流程
# ============================================================

# 保存真正的stdout，永远用它打印（避免被静默覆盖）
_REAL_STDOUT = None

def log(msg, end='\n'):
    """安全打印：始终使用真正的stdout，自动flush"""
    _REAL_STDOUT.write(msg + end)
    _REAL_STDOUT.flush()


def main():
    import time
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout

    resolved = resolve_script_config()
    run_method_names = resolved["enabled_run_methods"]
    all_method_names = resolved["all_method_names"]
    include_appendix3 = resolved["include_appendix3"]
    dataset_configs = resolved["dataset_configs"]
    n_runs = resolved["n_runs"]
    test_ratio = resolved["test_ratio"]
    
    log("=" * 90)
    log("  统一对比实验（脚本内配置 SCRIPT_CONFIG）")
    log(f"  数据集: {', '.join(ds for ds, _ in dataset_configs)}")
    log(f"  运行方法: {', '.join(run_method_names)}")
    if include_appendix3:
        log(f"  附加基线: {APPENDIX3_METHOD_NAME}（预存 ACC，不训练）")
    log(f"  重复次数: {n_runs}，test_ratio={test_ratio}")
    try:
        data_dir = check_data_directory(DEFAULT_DATA_DIR)
        log(f"  数据目录: {data_dir}")
    except FileNotFoundError as e:
        log("\n  [错误] " + str(e))
        sys.exit(1)
    log("=" * 90)
    
    appendix3_results = {}
    if include_appendix3:
        log("\n  加载附件3 FCM+FGS基线结果...")
        appendix3_results = load_appendix3_results()
        for ds, info in appendix3_results.items():
            log(f"    {ds}: ACC={info['acc_mean']:.4f}±{info['acc_std']:.4f} (n={info['n_runs']}次)")

    total_tasks = len(dataset_configs) * n_runs * len(run_method_names)
    completed_tasks = 0
    start_time = time.time()
    
    # 存储所有结果
    all_results = []
    
    n_datasets = len(dataset_configs)
    for ds_idx, (ds_name, load_func) in enumerate(dataset_configs):
        log(f"\n{'='*70}")
        log(f"  [{ds_idx+1}/{n_datasets}] 数据集: {ds_name}")
        log(f"{'='*70}")
        
        try:
            loader = DataLoader(data_dir=data_dir)
            # 静默加载
            import io as _io
            _devnull = _io.StringIO()
            _old = sys.stdout
            sys.stdout = _devnull
            try:
                X, y = getattr(loader, load_func)(normalize=True)
            finally:
                sys.stdout = _old
            
            n_clusters = len(np.unique(y))
            log(f"  样本数={X.shape[0]}, 特征数={X.shape[1]}, 类别数={n_clusters}")
            
            # 每个方法的结果收集
            method_results = {m: {'acc': [], 'ari': [], 'nmi': []} for m in run_method_names}
            
            for run_id in range(n_runs):
                seed = 42 + run_id
                
                # 数据分割（所有方法使用相同的分割）
                loader.data = X
                loader.labels = y
                X_train, X_test, y_train, y_test = loader.split_train_test(
                    test_ratio=test_ratio, random_state=seed
                )
                
                log(f"\n  [运行 {run_id+1}/{n_runs}] seed={seed}")
                
                all_method_funcs = {
                    'KMeans':         lambda s: run_kmeans(X_train, X_test, y_test, n_clusters, s),
                    'FCM':            lambda s: run_fcm(X_train, X_test, y_test, n_clusters, s),
                    'PFCM':           lambda s: run_pfcm(X_train, X_test, y_test, n_clusters, s),
                    'FWFCM':          lambda s: run_fwfcm(X_train, X_test, y_test, n_clusters, s),
                    'FWPFCM':         lambda s: run_fwpfcm(X_train, X_test, y_test, n_clusters, s),
                    PROPOSED_METHOD_NAME: lambda s: run_tank_get_fwpfcm(
                        X_train, X_test, y_train, y_test, n_clusters, s, ds_name
                    ),
                }
                method_funcs = [
                    (name, all_method_funcs[name])
                    for name in run_method_names
                ]

                for method_name, method_func in method_funcs:
                    t0 = time.time()
                    try:
                        acc, ari, nmi = method_func(seed)
                        method_results[method_name]['acc'].append(acc)
                        method_results[method_name]['ari'].append(ari)
                        method_results[method_name]['nmi'].append(nmi)
                        dt = time.time() - t0
                        completed_tasks += 1
                        # 进度条
                        pct = completed_tasks / total_tasks * 100
                        elapsed = time.time() - start_time
                        eta = elapsed / completed_tasks * (total_tasks - completed_tasks)
                        eta_min = int(eta // 60)
                        eta_sec = int(eta % 60)
                        log(f"    {method_name:<20} ACC={acc:.4f} ARI={ari:.4f} NMI={nmi:.4f}  "
                            f"({dt:.1f}s) [{pct:5.1f}% ETA {eta_min}m{eta_sec:02d}s]")
                    except Exception as e:
                        completed_tasks += 1
                        log(f"    {method_name:<20} 失败: {e}")
                        method_results[method_name]['acc'].append(np.nan)
                        method_results[method_name]['ari'].append(np.nan)
                        method_results[method_name]['nmi'].append(np.nan)
            
            # 收集6种运行方法的结果
            for method in run_method_names:
                for run_id in range(n_runs):
                    all_results.append({
                        'Dataset': ds_name,
                        'Method': method,
                        'Run': run_id + 1,
                        'ACC': method_results[method]['acc'][run_id],
                        'ARI': method_results[method]['ari'][run_id],
                        'NMI': method_results[method]['nmi'][run_id]
                    })
            
            # 收集附件3 FCM+FGS基线结果（只有ACC，没有ARI/NMI）
            if include_appendix3 and ds_name in appendix3_results:
                a3 = appendix3_results[ds_name]
                for run_id, acc_val in enumerate(a3['acc_values']):
                    all_results.append({
                        'Dataset': ds_name,
                        'Method': 'FCM+FGS(附件3)',
                        'Run': run_id + 1,
                        'ACC': acc_val,
                        'ARI': np.nan,  # 附件3没有ARI
                        'NMI': np.nan   # 附件3没有NMI
                    })
            
            # 打印数据集汇总（包含所有7种方法）
            log(f"\n  [{ds_name}] 汇总 (均值±标准差):")
            log(f"  {'方法':<22} {'ACC':<20} {'ARI':<20} {'NMI':<20}")
            log(f"  {'-'*82}")
            for method in run_method_names:
                accs = [v for v in method_results[method]['acc'] if not np.isnan(v)]
                aris = [v for v in method_results[method]['ari'] if not np.isnan(v)]
                nmis = [v for v in method_results[method]['nmi'] if not np.isnan(v)]
                if accs:
                    log(f"  {method:<22} "
                        f"{np.mean(accs):.4f}±{np.std(accs):.4f}     "
                        f"{np.mean(aris):.4f}±{np.std(aris):.4f}     "
                        f"{np.mean(nmis):.4f}±{np.std(nmis):.4f}")
                else:
                    log(f"  {method:<22} 全部失败")
            
            # 打印附件3结果
            if include_appendix3 and ds_name in appendix3_results:
                a3 = appendix3_results[ds_name]
                log(f"  {'FCM+FGS(附件3)':<22} "
                    f"{a3['acc_mean']:.4f}±{a3['acc_std']:.4f}     "
                    f"{'N/A':<18} {'N/A':<18}")
        
        except Exception as e:
            log(f"  [错误] 数据集 {ds_name} 处理失败: {e}")
            import traceback
            traceback.print_exc(file=_REAL_STDOUT)
    
    total_time = time.time() - start_time
    log(f"\n  总耗时: {int(total_time//60)}分{int(total_time%60)}秒")
    
    # ============================================================
    # 保存结果到Excel
    # ============================================================
    log("\n" + "=" * 90)
    log("  保存结果")
    log("=" * 90)
    
    results_df = pd.DataFrame(all_results)
    
    os.makedirs('results/comparison', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    excel_path = f'results/comparison/comparison_results_{timestamp}.xlsx'
    
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Sheet 1: 详细结果
        results_df.to_excel(writer, sheet_name='详细结果', index=False)
        
        # Sheet 2: 汇总表（论文用）
        summary_rows = []
        for ds_name, _ in dataset_configs:
            ds_data = results_df[results_df['Dataset'] == ds_name]
            for method in all_method_names:
                m_data = ds_data[ds_data['Method'] == method]
                acc_vals = m_data['ACC'].dropna()
                ari_vals = m_data['ARI'].dropna()
                nmi_vals = m_data['NMI'].dropna()
                
                if len(acc_vals) > 0:
                    row = {
                        'Dataset': ds_name,
                        'Method': method,
                        'ACC_mean': np.mean(acc_vals),
                        'ACC_std': np.std(acc_vals),
                        'ACC': f"{np.mean(acc_vals):.4f}±{np.std(acc_vals):.4f}",
                    }
                    if len(ari_vals) > 0:
                        row['ARI_mean'] = np.mean(ari_vals)
                        row['ARI_std'] = np.std(ari_vals)
                        row['ARI'] = f"{np.mean(ari_vals):.4f}±{np.std(ari_vals):.4f}"
                    else:
                        row['ARI_mean'] = np.nan
                        row['ARI_std'] = np.nan
                        row['ARI'] = 'N/A'
                    if len(nmi_vals) > 0:
                        row['NMI_mean'] = np.mean(nmi_vals)
                        row['NMI_std'] = np.std(nmi_vals)
                        row['NMI'] = f"{np.mean(nmi_vals):.4f}±{np.std(nmi_vals):.4f}"
                    else:
                        row['NMI_mean'] = np.nan
                        row['NMI_std'] = np.nan
                        row['NMI'] = 'N/A'
                    summary_rows.append(row)
        
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_excel(writer, sheet_name='汇总表', index=False)
        
        # Sheet 3: 论文格式表（每个指标一个透视表）
        for metric in ['ACC', 'ARI', 'NMI']:
            pivot_data = []
            for ds_name, _ in dataset_configs:
                row = {'Dataset': ds_name}
                for method in all_method_names:
                    mask = (summary_df['Dataset'] == ds_name) & (summary_df['Method'] == method)
                    if mask.any():
                        row[method] = summary_df.loc[mask, metric].values[0]
                    else:
                        row[method] = 'N/A'
                pivot_data.append(row)
            
            pivot_df = pd.DataFrame(pivot_data)
            pivot_df.to_excel(writer, sheet_name=f'{metric}对比', index=False)
    
    log(f"\n  结果已保存到: {excel_path}")
    
    # ============================================================
    # 打印最终论文格式表
    # ============================================================
    log("\n" + "=" * 90)
    log("  论文格式对比表")
    log("=" * 90)
    
    for metric in ['ACC', 'ARI', 'NMI']:
        log(f"\n  ===== {metric} 对比 =====")
        header = f"  {'Dataset':<12}"
        for m in all_method_names:
            header += f" {m:<18}"
        log(header)
        log(f"  {'-'*145}")
        
        for ds_name, _ in dataset_configs:
            row_str = f"  {ds_name:<12}"
            # 找出最优值（所有7种方法中比较）
            best_val = -1
            for method in all_method_names:
                mask = (summary_df['Dataset'] == ds_name) & (summary_df['Method'] == method)
                if mask.any():
                    val = summary_df.loc[mask, f'{metric}_mean'].values[0]
                    if not np.isnan(val) and val > best_val:
                        best_val = val
            
            for method in all_method_names:
                mask = (summary_df['Dataset'] == ds_name) & (summary_df['Method'] == method)
                if mask.any():
                    val = summary_df.loc[mask, metric].values[0]
                    mean_val = summary_df.loc[mask, f'{metric}_mean'].values[0]
                    if val == 'N/A' or (isinstance(mean_val, float) and np.isnan(mean_val)):
                        row_str += f" {'N/A':<18}"
                    elif abs(mean_val - best_val) < 1e-6:
                        row_str += f" *{val}*       "[:19]
                    else:
                        row_str += f" {val}         "[:19]
                else:
                    row_str += f" {'N/A':<18}"
            log(row_str)
    
    log("\n" + "=" * 90)
    log("  (* 表示最优结果)")
    log("  实验完成！")
    log("=" * 90)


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
