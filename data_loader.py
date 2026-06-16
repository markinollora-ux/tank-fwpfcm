# -*- coding: utf-8 -*-
"""
数据集加载器模块

支持多种UCI机器学习库数据集格式的加载：
- iris
- glass
- wdbc
- seeds
- haberman
- Robot
- knowledge

"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import StratifiedShuffleSplit


def get_project_root():
    """项目根目录（src 的上一级）。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _data_dir_has_datasets(data_dir):
    """判断目录是否像本项目的 data 目录（至少含 iris.data）。"""
    return os.path.isfile(os.path.join(data_dir, "iris.data"))


def resolve_data_dir(data_dir='data'):
    """
    解析数据集目录为绝对路径。

    默认 data：始终使用 <项目根>/data，与当前工作目录无关。
    自定义相对路径：先 <项目根>，再 cwd；目录须含 iris.data 才采纳。
    """
    root = get_project_root()
    norm = os.path.normpath(data_dir)

    if os.path.isabs(norm):
        return norm

    # 默认数据集目录：固定项目根 data/
    if norm in ("data", os.path.join(".", "data")):
        return os.path.join(root, "data")

    candidates = [
        os.path.join(root, norm),
        os.path.abspath(norm),
    ]
    for path in candidates:
        if os.path.isdir(path) and _data_dir_has_datasets(path):
            return path

    # 目录存在但缺文件时仍返回项目根下路径，便于报错信息指向正确位置
    fallback = os.path.join(root, norm)
    if os.path.isdir(fallback):
        return fallback
    if os.path.isdir(candidates[1]):
        return candidates[1]
    return fallback


class DataLoader:
    """
    UCI数据集加载器
    
    支持加载多种UCI数据集格式，统一转换为numpy数组。
    
    支持的数据集:
        - iris: 鸢尾花数据集（150样本，4特征，3类别）
        - glass: 玻璃识别数据集（214样本，9特征，6类别）
        - wdbc: 威斯康星乳腺癌数据集（569样本，30特征，2类别）
        - seeds: 小麦种子数据集（210样本，7特征，3类别）
        - haberman: 哈伯曼生存数据集（306样本，3特征，2类别）
        - Robot: 机器人执行失败数据集（未知样本数，未知特征数，未知类别数）
        - knowledge: 用户知识建模数据集（258样本，5特征，4类别）
    
    属性:
        data (ndarray): 特征数据，形状 (n_samples, n_features)
        labels (ndarray): 标签数据，形状 (n_samples,)
        feature_names (list): 特征名称列表
        dataset_name (str): 数据集名称
        n_samples (int): 样本数
        n_features (int): 特征数
        n_classes (int): 类别数
    
    示例:
        >>> from data_loader import DataLoader
        >>> loader = DataLoader()
        >>> X, y = loader.load_iris()
        >>> print(f"加载了 {X.shape[0]} 个样本，{X.shape[1]} 个特征")
    """
    
    def __init__(self, data_dir='data'):
        """
        初始化数据加载器
        
        参数:
            data_dir (str): 数据集目录路径（默认 <项目根>/data，与运行 cwd 无关）
        """
        self.data_dir = os.path.normpath(resolve_data_dir(data_dir))
        self.data = None
        self.labels = None
        self.feature_names = None
        self.dataset_name = None
        self.n_samples = 0
        self.n_features = 0
        self.n_classes = 0
    
    def _load_csv(self, filename, separator=',', header=None, 
                  label_column=-1, label_map=None):
        """
        通用CSV加载函数
        
        参数:
            filename: 文件名
            separator: 分隔符
            header: 是否有标题行
            label_column: 标签列索引（-1表示最后一列）
            label_map: 标签映射字典
        
        返回:
            data: 特征数据
            labels: 标签数据
        """
        filepath = os.path.join(self.data_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                "数据集文件不存在: {}\n"
                "  data_dir={}\n"
                "  请将数据放在项目 data/ 目录，或初始化 DataLoader(data_dir=绝对路径)".format(
                    filepath, self.data_dir
                )
            )
        
        # 读取CSV文件
        # 正则表达式分隔符需要 python 引擎
        engine = 'python' if separator and ('\\' in separator or '+' in separator or '*' in separator) else None
        df = pd.read_csv(filepath, sep=separator, header=header, engine=engine)
        
        # 提取标签
        if label_column == -1:
            label_column = df.shape[1] - 1
        
        labels = df.iloc[:, label_column].values
        
        # 提取特征（排除标签列）
        feature_cols = [i for i in range(df.shape[1]) if i != label_column]
        data = df.iloc[:, feature_cols].values
        
        # 标签映射
        if label_map is not None:
            labels = np.array([label_map.get(l, l) for l in labels])
        
        return data, labels
    
    def _normalize_data(self, data, method='minmax'):
        """
        数据标准化
        
        支持三种标准化方式：
        1. minmax: Min-Max 归一化到 [0,1]（适合三角形隶属度函数）
        2. zscore: Z-score 标准化（适合偏态分布数据）
        3. robust: 鲁棒归一化（基于四分位数，对异常值不敏感）
        
        参数:
            data: 原始数据
            method: 标准化方式，'minmax'、'zscore' 或 'robust'
        
        返回:
            normalized_data: 标准化后的数据
        """
        if method == 'zscore':
            mean = np.mean(data, axis=0)
            std = np.std(data, axis=0)
            std[std == 0] = 1
            normalized_data = (data - mean) / std
        elif method == 'robust':
            # 基于四分位数的鲁棒归一化，映射到 [0,1] 区间
            q1 = np.percentile(data, 2, axis=0)
            q3 = np.percentile(data, 98, axis=0)
            data_range = q3 - q1
            data_range[data_range == 0] = 1
            normalized_data = (data - q1) / data_range
            normalized_data = np.clip(normalized_data, 0, 1)
        else:  # minmax
            data_min = np.min(data, axis=0)
            data_max = np.max(data, axis=0)
            data_range = data_max - data_min
            data_range[data_range == 0] = 1
            normalized_data = (data - data_min) / data_range
        
        return normalized_data
    
    def load_iris(self, normalize=True):
        """
        加载鸢尾花数据集 (Iris)
        
        描述:
            - 样本数: 150
            - 特征数: 4 (花萼长度、花萼宽度、花瓣长度、花瓣宽度）
            - 类别数: 3 (Setosa、Versicolor、Virginica)
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (150, 4)
            labels: 标签数据，形状 (150,)
        """
        filename = 'iris.data'
        separator = ','
        
        data, labels = self._load_csv(filename, separator=separator)
        
        # 标签映射
        label_map = {
            'Iris-setosa': 0,
            'Iris-versicolor': 1,
            'Iris-virginica': 2
        }
        labels = np.array([label_map.get(str(l).strip(), l) for l in labels])
        
        if normalize:
            data = self._normalize_data(data)
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'Iris'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def load_glass(self, normalize=True):
        """
        加载玻璃识别数据集 (Glass)
        
        描述:
            - 样本数: 214
            - 特征数: 9 (折射率、钠、镁、铝、硅、钾、钙、钡、铁）
            - 类别数: 6 (建筑浮法玻璃、建筑非浮法玻璃、车辆玻璃、容器玻璃、餐具玻璃、前照灯玻璃）
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (214, 9)
            labels: 标签数据，形状 (214,)
        """
        filename = 'glass.data'
        separator = ','
        
        data, labels = self._load_csv(filename, separator=separator)
        
        # 移除第一列（ID列），只保留 9 个特征
        data = data[:, 1:]
        
        # 标签映射：原始标签 1,2,3,5,6,7（缺少4），重映射为连续 0-5
        raw_labels = labels.astype(int)
        unique_raw = sorted(np.unique(raw_labels))
        label_remap = {old: new for new, old in enumerate(unique_raw)}
        labels = np.array([label_remap[l] for l in raw_labels])
        
        if normalize:
            data = self._normalize_data(data)
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'Glass'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = ['RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe']
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def load_wdbc(self, normalize=True):
        """
        加载威斯康星乳腺癌数据集 (WDBC)
        
        描述:
            - 样本数: 569
            - 特征数: 30 (10个特征的均值、标准误差和最坏值）
            - 类别数: 2 (良性、恶性）
            - 格式: ID, 诊断(M/B), 特征1-30
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (569, 30)
            labels: 标签数据，形状 (569,)
        """
        filename = 'wdbc.data'
        separator = ','
        
        # WDBC格式: col0=ID, col1=M/B标签, col2-31=30个特征
        data, labels = self._load_csv(filename, separator=separator, label_column=1)
        
        # 排除ID列（col0，在去掉label_column=1后ID在第0列）
        data = data[:, 1:]  # 去掉ID列，保留30个特征
        
        # 标签映射
        label_map = {'B': 0, 'M': 1}
        labels = np.array([label_map.get(str(l).strip(), l) for l in labels])
        
        if normalize:
            data = self._normalize_data(data)
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'WDBC'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = [f'Feature {i+1}' for i in range(30)]
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def load_seeds(self, normalize=True):
        """
        加载小麦种子数据集 (Seeds)
        
        描述:
            - 样本数: 210
            - 特征数: 7 (面积、周长、紧密度、长度、宽度、不对称系数、沟槽长度）
            - 类别数: 3 (Kama、Rosa、Canadian）
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (210, 7)
            labels: 标签数据，形状 (210,)
        """
        filename = 'seeds.txt'
        separator = r'\s+' 
        
        data, labels = self._load_csv(filename, separator=separator, header=None)
        
        # 标签已经是数字 (1-3)
        labels = labels.astype(int) - 1  # 转换为 0-2
        
        if normalize:
            data = self._normalize_data(data)
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'Seeds'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = ['Area', 'Perimeter', 'Compactness', 'Length', 
                        'Width', 'Asymmetry', 'Groove']
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def load_haberman(self, normalize=True):
        """
        加载哈伯曼生存数据集 (Haberman)
        
        描述:
            - 样本数: 306
            - 特征数: 3 (年龄、手术年份、阳性淋巴结数）
            - 类别数: 2 (5年存活、5年内死亡）
        
        特殊处理:
            - Nodes 特征（阳性淋巴结数）有极端偏态分布（大部分0-5，少数到50+）
            - 对 Nodes 特征先做 log1p 变换再归一化
            - 使用 robust 鲁棒归一化（基于分位数）映射到 [0,1]
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (306, 3)
            labels: 标签数据，形状 (306,)
        """
        filename = 'haberman.data'
        separator = ','
        
        data, labels = self._load_csv(filename, separator=separator)
        
        # 标签已经是数字 (1-2)
        labels = labels.astype(int) - 1  # 转换为 0-1
        
        if normalize:
            # 对 Nodes 特征（第3列, index=2）做 log1p 变换处理偏态
            data[:, 2] = np.log1p(data[:, 2])
            
            # 使用 robust 鲁棒归一化（基于分位数），保持 [0,1] 区间
            data = self._normalize_data(data, method='robust')
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'Haberman'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = ['Age', 'Year', 'Nodes']
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def load_robot(self, normalize=True):
        """
        加载机器人执行失败数据集 (Robot / Wall-Following)
        
        描述:
            - 样本数: 5456
            - 特征数: 24 (超声波传感器读数)
            - 类别数: 4 (Move-Forward, Slight-Right-Turn, Sharp-Right-Turn, Slight-Left-Turn)
            - 来源: UCI Machine Learning Repository
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (5456, 24)
            labels: 标签数据，形状 (5456,)
        """
        filename = 'Robot.data'
        separator = ','
        
        data, labels = self._load_csv(filename, separator=separator)
        
        # 标签映射：将字符串标签映射为数字
        label_map = {
            'Move-Forward': 0,
            'Slight-Right-Turn': 1,
            'Sharp-Right-Turn': 2,
            'Slight-Left-Turn': 3
        }
        labels = np.array([label_map.get(str(l).strip(), l) for l in labels])
        labels = labels.astype(int)
        
        if normalize:
            data = self._normalize_data(data)
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'Robot'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = [f'Sensor {i+1}' for i in range(self.n_features)]
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def load_knowledge(self, normalize=True):
        """
        加载用户知识建模数据集 (Knowledge / User Knowledge Modeling)
        
        描述:
            - 样本数: 258
            - 特征数: 5 (STG, SCG, STR, LPR, PEG)
            - 类别数: 4 (very_low, Low, Middle, High)
            - 来源: UCI Machine Learning Repository
        
        特征说明:
            - STG: 学习目标的学习时间
            - SCG: 学习目标相关对象的重复次数
            - STR: 学习目标相关对象的学习时间
            - LPR: 学习目标的考试表现
            - PEG: 学习目标相关对象的考试表现
        
        参数:
            normalize: 是否标准化数据
        
        返回:
            data: 特征数据，形状 (258, 5)
            labels: 标签数据，形状 (258,)
        """
        filename = 'knowledge.csv'
        separator = ','
        
        # knowledge.csv 有表头行
        data, labels = self._load_csv(filename, separator=separator, header=0)
        
        # 标签映射：将文本标签映射为数字
        label_map = {
            'very_low': 0,
            'Low': 1,
            'Middle': 2,
            'High': 3
        }
        labels = np.array([label_map.get(str(l).strip(), l) for l in labels])
        
        if normalize:
            data = self._normalize_data(data)
        
        self.data = data
        self.labels = labels
        self.dataset_name = 'Knowledge'
        self.n_samples = data.shape[0]
        self.n_features = data.shape[1]
        self.n_classes = len(np.unique(labels))
        
        feature_names = ['STG', 'SCG', 'STR', 'LPR', 'PEG']
        self.feature_names = feature_names
        
        print(f"   加载 {self.dataset_name}: {self.n_samples} 样本, {self.n_features} 特征, {self.n_classes} 类别")
        
        return data, labels
    
    def get_dataset_info(self):
        """
        获取当前加载数据集的信息
        
        返回:
            info: 数据集信息字典
        """
        info = {
            'dataset_name': self.dataset_name,
            'n_samples': self.n_samples,
            'n_features': self.n_features,
            'n_classes': self.n_classes,
            'feature_names': self.feature_names,
            'class_distribution': {int(k): int(v) 
                                 for k, v in zip(*np.unique(self.labels, return_counts=True))}
        }
        return info
    
    def split_train_test(self, test_ratio=0.3, random_state=None):
        """
        分割训练集和测试集（分层采样）
        
        使用分层采样确保训练集和测试集中各类别的比例一致，
        避免小类别在某个集合中缺失。
        
        参数:
            test_ratio: 测试集比例
            random_state: 随机种子
        
        返回:
            X_train, X_test, y_train, y_test
        """
        if self.data is None:
            raise ValueError("尚未加载数据集")
        
        # 使用分层采样
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, 
                                      random_state=random_state)
        
        train_indices, test_indices = next(sss.split(self.data, self.labels))
        
        X_train = self.data[train_indices]
        X_test = self.data[test_indices]
        y_train = self.labels[train_indices]
        y_test = self.labels[test_indices]
        
        return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    # 简单测试
    print("=" * 60)
    print("数据加载器测试")
    print("=" * 60)
    
    loader = DataLoader()
    
    # 测试加载所有数据集
    datasets = [
        ('Iris', loader.load_iris),
        ('Glass', loader.load_glass),
        ('Seeds', loader.load_seeds),
        ('Haberman', loader.load_haberman),
        ('WDBC', loader.load_wdbc),
        ('Robot', loader.load_robot),
        ('Knowledge', loader.load_knowledge)
    ]
    
    for name, load_func in datasets:
        try:
            print(f"\n[加载 {name}]")
            X, y = load_func(normalize=True)
            print(f"   数据形状: {X.shape}")
            print(f"   标签形状: {y.shape}")
            print(f"   类别分布: {dict(zip(*np.unique(y, return_counts=True)))}")
        except Exception as e:
            print(f"   加载失败: {e}")
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
