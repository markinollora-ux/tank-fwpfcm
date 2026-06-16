# GET-FWPFCM-FGS: 开放世界未知目标发现方法

基于广义证据理论（GET）与特征加权可能性模糊C均值（FWPFCM）结合FGS的开放世界未知目标发现方法。

## 📋 项目概述

本项目实现了一种面向开放世界的未知目标发现方法，主要包含以下三个创新点：

1. **创新点1**：GBPA引导的特征权重初始化
   - 基于广义基本概率指派（GBPA）计算特征权重
   - 考虑特征的判别能力和不确定性

2. **创新点2**：基于m(∅)动态阈值的未知类别发现
   - 使用四分位距（IQR）计算动态阈值
   - 结合DBSCAN密度聚类确认新类别

3. **创新点3**：结合证据距离的聚类有效性指标（ESC）
   - 改进传统轮廓系数，结合证据理论
   - 更适合开放世界聚类评估

## 📁 项目结构

```
GET_FWPFCM_FGS_Project/
├── src/                          # 源代码目录
│   ├── __init__.py              # 包初始化
│   ├── enhanced_gbpa.py         # GBPA计算与未知类别检测
│   ├── fwpfcm.py               # 特征加权可能性模糊C均值
│   ├── fgs.py                  # 模糊间隙统计
│   ├── evidence_silhouette.py   # 证据轮廓系数评估
│   ├── visualization.py         # 可视化模块
│   ├── data_loader.py           # 数据集加载器
│   └── experiment_runner.py     # 实验运行器
├── data/                        # 数据集目录
│   ├── iris.data               # 鸢尾花数据集
│   ├── glass.data              # 玻璃识别数据集
│   ├── wdbc.data               # 乳腺癌数据集
│   ├── seeds.txt              # 小麦种子数据集
│   ├── haberman.data           # 哈伯曼生存数据集
│   └── Robot.data             # 机器人执行失败数据集
├── results/                     # 结果输出目录
│   ├── figures/               # 可视化图表
│   └── experiments/           # Excel实验结果
├── main.py                      # 主程序入口（演示完整流程）
├── run_experiments.py           # 批量实验脚本
├── requirements.txt             # Python依赖列表
└── README.md                   # 项目说明文档
```

## 🔧 环境要求

- Python 3.8+
- 详见 `requirements.txt`

## 📦 安装步骤

### 1. 克隆或下载项目

```bash
# 如果从GitHub克隆
git clone <repository-url>
cd GET_FWPFCM_FGS_Project

# 或者直接使用解压后的文件夹
cd d:/temp_zq/28_kaifangshijiejulei/GET_FWPFCM_FGS_Project
```

### 2. 安装依赖

```bash
# 使用pip安装
pip install -r requirements.txt

# 或者使用conda
conda install numpy scipy scikit-learn matplotlib seaborn pandas openpyxl
```

### 3. 验证安装

```bash
# 测试核心模块
python src/enhanced_gbpa.py
python src/fwpfcm.py
python src/fgs.py
python src/evidence_silhouette.py
```

## 🚀 使用方法

### 方法1：运行主程序（推荐新手）

运行演示脚本，查看完整的流程：

```bash
python main.py
```

该脚本会：
1. 加载Iris数据集
2. 使用FGS确定最优聚类数K
3. 训练GBPA模型
4. 使用GBPA引导的特征权重初始化FWPFCM
5. 计算ESC评估聚类质量
6. 生成5种可视化图表并保存到 `results/figures/` 目录

### 方法2：批量运行实验

在所有数据集上运行多次实验并生成Excel报告：

```bash
python run_experiments.py
```

该脚本会：
- 在4个数据集（Iris、Glass、Seeds、Haberman）上各运行10次实验
- 生成详细的Excel结果报告，保存到 `results/experiments/` 目录
- Excel包含：详细结果、汇总结果、平均结果、配置信息

### 方法3：自定义使用

作为Python模块导入使用：

```python
from src.data_loader import DataLoader
from src.enhanced_gbpa import EnhancedGBPA
from src.fwpfcm import FWPFCM
from src.fgs import FGS
from src.evidence_silhouette import EvidenceSilhouetteCoefficient
from src.visualization import Visualizer
from src.experiment_runner import ExperimentRunner
from src.pipeline import GETPipeline

# 1. 加载数据
loader = DataLoader(data_dir='data')
X, y = loader.load_iris(normalize=True)
X_train, X_test, y_train, y_test = loader.split_train_test(
    test_ratio=0.3, random_state=42
)

# 2. 训练GBPA
gbpa = EnhancedGBPA(
    beta=1.5,
    min_samples=5,
    evidence_mode='single',          # 'single' or 'pairwise'
    use_gaussian_fallback=False      # 默认关闭，避免与扩边界三角重复补丁
)
gbpa.train_models(X_train, y_train)
gbpa_matrix, m_empty = gbpa.calculate_gbpa(X_test)
unknown_labels, info = gbpa.detect_unknown_classes(X_test)

# 3. 训练FWPFCM
fwpfcm = FWPFCM(n_clusters=3, m=2.0)
fwpfcm.fit(X_train, y_train=y_train, gbpa_empty_mass=m_empty_train)
labels = fwpfcm.labels

# 或使用统一契约接口（推荐）
pipeline = GETPipeline(
    gbpa_config={'evidence_mode': 'single'},
    fwpfcm_config={'n_clusters': 3, 'enable_degenerate_fix': True}
)
out = pipeline.run(X_train, y_train, X_test)
labels = out['test_predictions']

# 4. 可视化
viz = Visualizer()
viz.plot_clustering_scatter(X, labels, "聚类结果")
viz.show()
```

## 📊 可视化功能

本项目包含5种可视化图表：

1. **聚类结果散点图** - 使用PCA降维到2维显示聚类结果
2. **m(∅)分布直方图** - 显示空集质量分布和动态阈值
3. **特征权重柱状图** - 显示各特征的权重分布
4. **FGS曲线图** - 显示Gap曲线和最优K
5. **收敛曲线图** - 显示算法的收敛过程

所有图表会自动保存到 `results/figures/` 目录，格式为PNG，DPI为300。

## 📈 实验结果

运行 `run_experiments.py` 后，会在 `results/experiments/` 目录生成Excel文件，包含：

- **详细结果**：每次实验的完整记录
- **汇总结果**：所有实验的关键指标
- **平均结果**：按数据集统计的平均性能
- **配置信息**：实验使用的参数配置

主要评估指标：
- **准确率**：聚类准确率
- **ARI**：调整兰德指数
- **NMI**：归一化互信息
- **ESC**：证据轮廓系数

## 🔬 支持的数据集

本项目支持以下UCI机器学习库数据集：

1. **Iris** - 鸢尾花数据集（150样本，4特征，3类别）
2. **Glass** - 玻璃识别数据集（214样本，9特征，6类别）
3. **WDBC** - 乳腺癌数据集（569样本，30特征，2类别）
4. **Seeds** - 小麦种子数据集（210样本，7特征，3类别）
5. **Haberman** - 哈伯曼生存数据集（306样本，3特征，2类别）
6. **Robot** - 机器人执行失败数据集

## 📝 代码说明

所有核心模块都包含详细的中文注释，包括：

- **enhanced_gbpa.py**：GBPA计算与未知类别检测（372行，详细注释）
- **fwpfcm.py**：特征加权可能性模糊C均值（373行，详细注释）
- **fgs.py**：模糊间隙统计确定最优K（134行，详细注释）
- **evidence_silhouette.py**：证据轮廓系数评估（360行，详细注释）

每个模块的头部都有完整的功能说明、算法原理和使用示例。

## ⚙️ 参数配置

主要参数说明：

### GBPA参数
- `beta`: 动态阈值参数（默认1.5），控制未知类别检测敏感度
- `min_samples`: 确认新类别的最小样本数（默认5）
- `evidence_mode`: 证据建模模式（`single`/`pairwise`）
- `use_gaussian_fallback`: 是否启用高斯后备隶属度（默认关闭）

### FWPFCM参数
- `n_clusters`: 聚类数目（自动确定）
- `m`: 模糊指数（默认2.0）
- `eta`: 可能性指数（默认2.0）
- `lambda_w`: 特征权重正则化参数（默认0.5）
- `enable_degenerate_fix`: 是否启用簇退化修复（默认开启）
- `enable_entropy_monitor`: 是否记录权重熵监控（默认开启）

### FGS参数
- `max_clusters`: 最大聚类数（默认10）
- `B_monte_carlo`: 蒙特卡洛模拟次数（默认10）

### ESC参数
- `sample_ratio`: 采样比例（默认1.0，使用所有样本）

## 🐛 常见问题

### Q1: 运行时出现 "No module named 'xxx'" 错误

**A**: 确保已安装所有依赖：
```bash
pip install -r requirements.txt
```

### Q2: 图表不显示或乱码

**A**: 确保系统中安装了中文字体，或修改 `visualization.py` 中的字体设置：
```python
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # Windows
# 或
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans']  # Mac
```

### Q3: 实验运行时间很长

**A**: 可以减少以下参数：
- `n_runs`：减少每个数据集的运行次数（默认10）
- `B_monte_carlo`：减少蒙特卡洛模拟次数（默认10）
- `sample_ratio`：使用采样计算ESC（如0.5）

### Q4: 内存不足

**A**: 可以：
- 减小数据集或使用采样
- 设置 `sample_ratio < 1.0` 来采样计算ESC
- 减少 `B_monte_carlo` 的值

## 📄 参考文献

1. 广义证据理论（GET）
2. 模糊间隙统计（FGS）
3. 特征加权可能性模糊C均值（FWPFCM）
4. 证据轮廓系数（ESC）
5. Jousselme 证据距离

## 👨‍💻 作者信息

- **作者**: Lingma
- **版本**: 1.0
- **日期**: 2026-03-13

## 📄 许可证

本项目仅供学术研究使用。

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

如有问题，请提交Issue或联系作者。
