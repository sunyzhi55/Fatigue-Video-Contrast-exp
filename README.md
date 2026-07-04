# Fatigue-Video-Contrast-exp

基于原生视频数据的跨被试疲劳检测对比实验框架。

本项目为疲劳检测研究提供标准化的对比实验平台，支持从视频数据预处理到模型训练评估的完整流程。当前已集成 MDFG（AAAI 2025）方法，框架设计便于快速添加新的对比方法。

## 特性

- **视频端到端**：从原始视频提取 EAR 信号和小波特征，无需人工标注中间状态
- **三阶段训练**：可信样本筛选 → 细粒度标签生成 → 元学习分类
- **灵活验证策略**：K-Fold 交叉验证、Leave-One-Subject-Out（LOSO）、自定义 Fold 划分
- **完整实验管理**：配置自动保存、逐轮实时日志、混淆矩阵可视化
- **可扩展架构**：通过配置文件注册新对比方法，无需修改核心代码

## 目录结构

```
├── main.py                        # 主训练入口
├── mdfg_pipeline.py               # MDFG 三阶段训练流水线
├── preprocessing/
│   └── preprocess_video.py        # 视频预处理：视频 → EAR → 小波特征
├── configs/
│   ├── config.py                  # 配置解析
│   ├── experiments_object.py      # 实验配置注册表
│   └── experiments_mdfg.py        # MDFG 实验配置
├── models/
│   ├── mdfg_models.py             # HM-LSTM + DNN 模型定义
│   └── get_model.py               # 模型工厂
├── engine/
│   └── trainer.py                 # 通用训练循环
├── data/
│   └── dataset.py                 # 数据集加载器
├── utils/
│   ├── observer.py                # 指标跟踪与可视化
│   ├── basic.py                   # 优化器与学习率调度
│   ├── loss_function.py           # 损失函数
│   ├── reproducibility.py         # 随机种子管理
│   ├── model_stats.py             # Params/FLOPs 计算
│   └── swanlab_logger.py          # SwanLab 实验跟踪（可选）
├── test.py                        # 模型评估脚本
├── infer.py                       # 单图推理脚本
├── requirements/
│   ├── requirements_base.txt      # 框架基础依赖（所有方法共用）
│   └── requirements_mdfg.txt      # MDFG 方法专用依赖
├── MDFG/                          # MDFG 论文原始代码（参考）
└── paper/                         # 待复现论文
```

## 环境配置

每个对比方法的依赖独立管理，放在 `requirements/` 目录下。安装时先装基础依赖，再装对应方法的依赖：


一键安装常用python依赖：
```bash
pip install matplotlib tqdm nvitop tensorboard scikit-learn scikit-image opencv-python scipy torchmetrics pandas
```

```bash
# 1. 安装框架基础依赖（PyTorch, scikit-learn, tqdm 等）
pip install -r requirements/requirements_base.txt

# 2. 安装目标方法的依赖
pip install -r requirements/requirements_mdfg.txt    # MDFG
# pip install -r requirements/requirements_xxx.txt   # 后续其他方法
```

依赖文件说明：

| 文件 | 用途 |
|------|------|
| `requirements_base.txt` | 框架基础：PyTorch、scikit-learn、matplotlib 等，所有方法共用 |
| `requirements_mdfg.txt` | MDFG 专用：mediapipe（EAR 提取）、PyWavelets（小波变换）、scipy（GMM）、opencv-python（视频读取） |

## 数据集

### 目录结构

```
Data_original/
├── 01/                            # 被试编号
│   ├── alert/                     # 警觉状态
│   │   ├── easy/
│   │   │   └── training_video.mp4
│   │   └── hard/
│   │       └── training_video.mp4
│   ├── sleepy/                    # 困倦状态
│   │   ├── easy/
│   │   │   └── training_video.mp4
│   │   └── hard/
│   │       └── training_video.mp4
│   ├── result/                    # 校准与结果文件
│   └── STransG/                   # gaze 校准矩阵
├── 02/
├── ...
└── 20/
```

每个被试包含 alert（警觉）和 sleepy（困倦）两种状态，每种状态下有 easy 和 hard 两种任务难度的视频。easy 和 hard 数据在实验中独立使用，不混合。

### 数据预处理

由于原始数据为视频格式，需要先提取特征：

```bash
python preprocessing/preprocess_video.py \
    --data_dir /path/to/Data_original \
    --output_dir /path/to/preprocessed_features \
    --difficulty easy \
    --fps 30 \
    --detector mediapipe \
    --wavelet db4 \
    --max_level 3
```

预处理流程：

```
视频 → 人脸关键点检测 (MediaPipe) → EAR 序列提取
    → 滑动窗口分割 (1s 窗口, 0.5s 步长)
    → 小波包分解 (db4, 3层)
    → 第3层能量特征 (8维)
```

> 预处理依赖见 `requirements/requirements_mdfg.txt`。

输出文件：

```
preprocessed_features/
├── mdfg_easy_features.npy      # (N, 8) 小波特征矩阵
├── mdfg_easy_labels.npy        # (N,) 二分类标签 (0=alert, 1=sleepy)
├── mdfg_easy_subjects.npy      # (N,) 被试编号
└── mdfg_easy_metadata.json     # 预处理元数据
```

对 easy 和 hard 分别运行预处理，会生成对应的 `mdfg_easy_*` 和 `mdfg_hard_*` 文件。

## 快速开始

### 1. 修改数据路径

编辑 `configs/experiments_mdfg.py`，将 `data_dir` 和 `feature_dir` 修改为你的实际路径：

```python
"data_dir": "/your/path/to/Data_original",
"feature_dir": "/your/path/to/preprocessed_features",
```

### 2. 运行实验

```bash
nohup python main.py --exp_name MDFG_Easy_KFold > result_MDFG_Easy_KFold_0703.out &
nohup python main.py --exp_name MDFG_Easy_LOSO > result_MDFG_Easy_LOSO_0703.out &
nohup python main.py --exp_name MDFG_Hard_KFold > result_MDFG_Hard_KFold_0703.out &
nohup python main.py --exp_name MDFG_Hard_LOSO > result_MDFG_Hard_LOSO_0703.out &
```

### 可用配置

| 配置名 | 难度 | 验证策略 |
|--------|------|----------|
| `MDFG_Easy_KFold` | Easy | 5-Fold 交叉验证 |
| `MDFG_Hard_KFold` | Hard | 5-Fold 交叉验证 |
| `MDFG_Easy_LOSO` | Easy | Leave-One-Subject-Out |
| `MDFG_Hard_LOSO` | Hard | Leave-One-Subject-Out |

## 已集成方法

### MDFG — Multi-Dimensional Fine-Grained Modeling (AAAI 2025)

**论文**：*MDFG: Multi-Dimensional Fine-Grained Modeling for Fatigue Detection*

MDFG 将疲劳视为连续谱而非二值状态，通过三阶段流水线实现细粒度建模：

**Stage 1 — 可信样本筛选（HM-LSTM + SmallLoss）**

使用 3 层 Hierarchical Modular LSTM 对特征进行初步分类，训练 1 epoch 后按 per-sample loss 排序，选取每个类别中 loss 最低的前 50% 作为可信样本（clean），其余为待判定样本（remaining）。HM-LSTM 的核心机制是自适应边界检测——每层通过学习 boundary variable `z` 决定何时 FLUSH（开始新段）、COPY（保持状态）或 UPDATE（标准 LSTM 更新），实现不同时间尺度的特征提取。

**Stage 2 — 细粒度标签生成（KMeans + GMM）**

对可信样本按类别分别进行 KMeans 聚类（alert: c0=3 簇, fatigue: c1=5 簇），每簇拟合一个 GMM。取每个簇的主高斯分量，以 7 个混合比例 α ∈ {0, 0.1, 0.3, 0.5, 0.7, 0.9, 1} 合成 c0 × c1 × 7 = 105 个中间态分布。每个待判定样本通过最大似然匹配到最接近的合成分布，获得一个细粒度疲劳分数 α。

**Stage 3 — 元学习分类（DNN + Meta-Learning）**

MLP 分类器（59/8 → 128 → 64 → 32 → 2），配合元学习 pair-wise 对比损失。每个 batch 中，以少数类样本为 anchor 构造 5 个 pair（1 正对 + 4 负对），通过额外的 sigmoid 头预测 pair 相似度。Stage 2 的细粒度标签 α 作为样本权重参与训练：`weight = 1 + (1 - 2|α - 0.5|)`，边界样本（α ≈ 0.5）获得更高权重。

## 验证策略

### K-Fold 交叉验证

自动按被试进行 K-Fold 划分（保证同一被试不会同时出现在训练集和验证集中）：

```python
"validation_strategy": "k_fold",
"k_fold": 5,
```

### Leave-One-Subject-Out

每次留一个被试做验证，其余做训练：

```python
"validation_strategy": "loso",
```

### 自定义 Fold 划分

手动指定每个 Fold 的验证集被试：

```python
"fold_assignments": [
    {'fold_id': 1, 'val_subjects': [1, 2, 3, 4]},
    {'fold_id': 2, 'val_subjects': [5, 6, 7, 8]},
    {'fold_id': 3, 'val_subjects': [9, 10, 11, 12]},
    {'fold_id': 4, 'val_subjects': [13, 14, 15, 16]},
    {'fold_id': 5, 'val_subjects': [17, 18, 19, 20]},
],
```

或按字典格式指定：

```python
"val_subject_ids_per_fold": {
    1: [1, 2, 3, 4],
    2: [5, 6, 7, 8],
},
```

### 独立测试集

指定不参与训练/验证的测试被试，训练完成后自动用各 Fold 最佳模型评估：

```python
"test_subject_ids": [18, 19, 20],
```

## 实验输出

每次运行自动创建带时间戳的输出目录：

```
result_YYYYMMDD_HHMMSS_MDFG_Easy_KFold/
├── experiment_config.json              # 完整实验配置快照
├── fold_metrics.csv                    # 各 Fold 最佳指标汇总 + mean/std
├── history_fold1.csv                   # Fold 1 逐轮训练日志
├── history_fold2.csv                   # Fold 2 逐轮训练日志
├── ...
├── test_metrics.csv                    # 测试集评估（若有独立测试集）
├── fold_1/
│   ├── mdfg_best_model_fold1.pth       # 最佳模型权重
│   ├── scaler_fold1.pkl                # 特征归一化参数
│   ├── stage1_confident/               # 可信样本中间结果
│   └── stage2_fine_grained/            # 细粒度标签中间结果
└── fold_2/
    └── ...
```

### fold_metrics.csv

记录每个 Fold 最佳 epoch 的训练集和验证集指标，末两行为跨 Fold 的均值与标准差：

| 字段 | 说明 |
|------|------|
| `fold` | Fold 编号 / mean / std |
| `*_Accuracy` | 准确率 |
| `*_Precision` | 精确率 |
| `*_Recall` | 召回率（Sensitivity） |
| `*_Specificity` | 特异度 |
| `*_F1` | F1 分数 |
| `*_AUC` | ROC-AUC |
| `*_CohenKappa` | Cohen's Kappa |
| `*_TN / FP / FN / TP` | 混淆矩阵四值 |

> `*` 为 `train` 或 `val` 前缀。

### history_fold{N}.csv

包含每轮 epoch 的全部指标（训练集 + 验证集），字段与 fold_metrics.csv 相同，额外包含 `epoch` 和 `*_loss`。每轮 epoch 完成后实时写入磁盘。

## 关键超参数

在 `configs/experiments_mdfg.py` 中配置：

### Stage 1 — HM-LSTM

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mdfg_hm_epochs` | 1 | HM-LSTM 训练轮数 |
| `mdfg_hm_lr` | 0.001 | 学习率 |
| `mdfg_hm_wd` | 1e-4 | 权重衰减 |
| `mdfg_hm_size_list` | [32, 32, 32] | 各层隐藏单元数 |
| `mdfg_conf_ratio` | 0.5 | 可信样本比例 |

### Stage 2 — GMM

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mdfg_c0` | 3 | Alert 聚类数 |
| `mdfg_c1` | 5 | Fatigue 聚类数 |
| `mdfg_gmm_n0` | 2 | Alert 簇 GMM 分量数 |
| `mdfg_gmm_n1` | 2 | Fatigue 簇 GMM 分量数 |
| `mdfg_alphas` | [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1] | 疲劳分数级别 |

### Stage 3 — DNN + Meta-Learning

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mdfg_dnn_lr` | 0.001 | DNN 学习率 |
| `mdfg_dnn_wd` | 1e-3 | 权重衰减 |
| `mdfg_n_pairs` | 5 | 元学习 pair 数 |
| `epochs` | 200 | 训练轮数 |
| `batch_size` | 32 | 批大小 |

### 通用配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `difficulty` | "easy" | 任务难度（easy / hard） |
| `validation_strategy` | "k_fold" | 验证策略 |
| `k_fold` | 5 | K 折数 |
| `device` | "cuda:0" | 计算设备 |
| `seed` | 42 | 随机种子 |

## 添加新的对比方法

框架通过 `training_type` 字段路由到不同训练逻辑。添加新方法：

1. **依赖**：在 `requirements/` 下创建 `requirements_yourmethod.txt`，只写该方法特有的依赖
2. **模型**：在 `models/` 下创建模型文件
3. **配置**：在 `configs/` 下创建配置文件（如 `experiments_yourmethod.py`），在 `experiments_object.py` 中 `experiments.update()` 合并
4. **路由**：在 `main.py` 的 `main()` 函数中添加新的 `training_type` 分支
5. **流水线**：如需自定义训练逻辑，创建独立的 pipeline 文件

配置模板中需包含以下关键字段：

```python
"training_type": "your_method",    # 路由标识
"validation_strategy": "k_fold",   # 验证策略
"difficulty": "easy",              # 难度选择
"data_dir": "...",                 # 原始数据路径
"feature_dir": "...",              # 预处理特征路径
```

## 已知问题

- `np.isin()` 在比较 Python `int` 和 `numpy.int64` 时可能匹配失败，已通过显式 `astype(np.int64)` 修复
- `BatchNorm1d` 在 batch_size=1 时 eval 模式正常（使用 running stats），但 train 模式需 `drop_last=True`（已配置）
- HM-LSTM 参数初始化与设备绑定，需确保 CUDA 可用

## 引用

```bibtex
@inproceedings{wang2025mdfg,
  title={MDFG: Multi-Dimensional Fine-Grained Modeling for Fatigue Detection},
  author={Wang, Mei and Zhu, Xiaojie and Hu, Ruimin and Zhu, Dongliang and Liao, Liang and Ye, Mang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  year={2025}
}
```

## License

MIT
