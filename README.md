# Fatigue-Video-Contrast-exp

基于原生视频数据的跨被试疲劳检测对比实验框架。

本项目为疲劳检测研究提供标准化的对比实验平台，支持从视频数据预处理到模型训练评估的完整流程。当前已集成 MDFG（AAAI 2025）和 MIGCN（ESWA 2025）方法，框架设计便于快速添加新的对比方法。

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
├── migcn_pipeline.py              # MIGCN 训练流水线
├── preprocessing/
│   ├── preprocess_video.py        # 视频预处理：视频 → EAR → 小波特征 (MDFG)
│   └── preprocess_video_migcn.py  # 视频预处理：视频 → 面部区域 → ResNet-18 特征 (MIGCN)
├── configs/
│   ├── config.py                  # 配置解析
│   ├── experiments_object.py      # 实验配置注册表
│   ├── experiments_mdfg.py        # MDFG 实验配置
│   └── experiments_migcn.py       # MIGCN 实验配置
├── models/
│   ├── mdfg_models.py             # HM-LSTM + DNN 模型定义
│   ├── migcn_models.py            # MIGCN 模型 (GCN + MIRM + 融合)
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
│   ├── requirements_mdfg.txt      # MDFG 方法专用依赖
│   └── requirements_migcn.txt     # MIGCN 方法专用依赖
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
pip install -r requirements/requirements_migcn.txt   # MIGCN
# pip install -r requirements/requirements_xxx.txt   # 后续其他方法
```

依赖文件说明：

| 文件 | 用途 |
|------|------|
| `requirements_base.txt` | 框架基础：PyTorch、scikit-learn、matplotlib 等，所有方法共用 |
| `requirements_mdfg.txt` | MDFG 专用：mediapipe（EAR 提取）、PyWavelets（小波变换）、scipy（GMM）、opencv-python（视频读取） |
| `requirements_migcn.txt` | MIGCN 专用：mediapipe（人脸关键点）、opencv-python（视频读取、区域裁剪）、torchvision（ResNet-18） |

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

### MDFG 数据预处理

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

### MIGCN 数据预处理

MIGCN 需要不同的预处理流程：从视频中提取面部区域裁剪并通过 ResNet-18 提取多源特征。

```bash
python preprocessing/preprocess_video_migcn.py \
    --data_dir /path/to/Data_original \
    --output_dir /path/to/preprocessed_migcn \
    --difficulty easy \
    --fps 30 \
    --window_size 1.0 \
    --crop_size 112 \
    --feature_dim 64
```

预处理流程：

```
视频 → MediaPipe FaceMesh 人脸关键点检测
    → 6 个面部区域裁剪 (左眼, 右眼, 鼻子, 左嘴角, 右嘴角, 全局人脸)
    → ResNet-18 特征提取 + 投影 (512 → 64 维)
    → 滑动窗口分组 (non-overlapping, 1s 窗口)
```

> 预处理依赖见 `requirements/requirements_migcn.txt`。

输出文件：

```
preprocessed_migcn/
├── migcn_easy_features.npy      # (N, K*D) 多源特征 (K=6 区域 × D=64 维 = 384)
├── migcn_easy_labels.npy        # (N,) 二分类标签 (0=alert, 1=sleepy)
├── migcn_easy_subjects.npy      # (N,) 被试编号
└── migcn_easy_metadata.json     # 预处理元数据
```

## 快速开始

### 1. 修改数据路径

编辑 `configs/experiments_mdfg.py`，将 `data_dir` 和 `feature_dir` 修改为你的实际路径：

```python
"data_dir": "/your/path/to/Data_original",
"feature_dir": "/your/path/to/preprocessed_features",
```

编辑 `configs/experiments_migcn.py`，将 `data_dir` 和 `feature_dir` 修改为你的实际路径：

```python
"data_dir": "/your/path/to/Data_original",
"feature_dir": "/your/path/to/preprocessed_migcn",
```

### 2. 运行实验

```bash
# MDFG 实验
nohup python main.py --exp_name MDFG_Easy_KFold > result_MDFG_Easy_KFold_0703.out &
nohup python main.py --exp_name MDFG_Easy_LOSO > result_MDFG_Easy_LOSO_0703.out &
nohup python main.py --exp_name MDFG_Hard_KFold > result_MDFG_Hard_KFold_0703.out &
nohup python main.py --exp_name MDFG_Hard_LOSO > result_MDFG_Hard_LOSO_0703.out &

# MIGCN 实验
nohup python main.py --exp_name MIGCN_Easy_KFold > result_MIGCN_Easy_KFold.out &
nohup python main.py --exp_name MIGCN_Easy_LOSO > result_MIGCN_Easy_LOSO.out &
nohup python main.py --exp_name MIGCN_Hard_KFold > result_MIGCN_Hard_KFold.out &
nohup python main.py --exp_name MIGCN_Hard_LOSO > result_MIGCN_Hard_LOSO.out &
```

### 可用配置

| 配置名 | 方法 | 难度 | 验证策略 |
|--------|------|------|----------|
| `MDFG_Easy_KFold` | MDFG | Easy | 5-Fold 交叉验证 |
| `MDFG_Hard_KFold` | MDFG | Hard | 5-Fold 交叉验证 |
| `MDFG_Easy_LOSO` | MDFG | Easy | Leave-One-Subject-Out |
| `MDFG_Hard_LOSO` | MDFG | Hard | Leave-One-Subject-Out |
| `MIGCN_Easy_KFold` | MIGCN | Easy | 5-Fold 交叉验证 |
| `MIGCN_Hard_KFold` | MIGCN | Hard | 5-Fold 交叉验证 |
| `MIGCN_Easy_LOSO` | MIGCN | Easy | Leave-One-Subject-Out |
| `MIGCN_Hard_LOSO` | MIGCN | Hard | Leave-One-Subject-Out |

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

### MIGCN — Multi-Information Graph Convolutional Network (ESWA 2025)

**论文**：*Prior knowledge-guided multi-information graph convolutional network for driver drowsiness detection*

MIGCN 利用先验知识引导的多信息图卷积网络进行驾驶员疲劳检测。与 CNN/LSTM 等非结构化方法不同，MIGCN 通过图结构建模面部区域间的空间关系，保留多信息特征的结构化表达。

**MSFE — 多源特征提取模块 (Section 3.2)**

使用共享权重的 ResNet-18 从 6 个面部区域提取特征：5 个先验知识区域（左眼 le、右眼 re、鼻子 no、左嘴角 lm、右嘴角 rm，基于面部关键点定位裁剪）和 1 个全局人脸区域（gl，提供全局信息）。每个区域裁剪为 112×112，ResNet-18 提取 512 维特征后投影至 D=64 维。输出多源特征 M ∈ R^(L×K·D)，K=6, D=64。

**MIRM — 多信息表示模块 (Section 3.3)**

向多源特征注入四种信息以应对驾驶员个体差异：

- **类别信息 (Eq.6)**: K-means 聚类将多源特征分为 C 个簇，提供簇级别特征表示
- **注意力信息 (Eq.8-9)**: 参数无关的注意力机制，计算每个区域特征在所属簇中的能量占比，softmax 归一化后加权
- **时间信息 (Eq.11)**: 批次级 EMA 动态更新，M_t = α·M_{t-1} + (1-α)·M_t，建模疲劳的时间演变
- **均值增强 (Eq.14)**: 将同簇样本的区域特征均值叠加到当前样本，丰富特征表达

**MIGCN-F — 多信息图卷积与融合模块 (Section 3.3.4)**

- **图结构**: 6 个节点对应 6 个面部区域，先验邻接矩阵编码面部空间结构（如眼睛相邻、鼻子居中连接所有区域），所有先验节点连接全局节点。邻接矩阵可学习微调。
- **GCN (Eq.16)**: 2 层图卷积，W1: 64→128, W2: 128→64，带自环的对称归一化邻接矩阵
- **融合 (Eq.18)**: E = (1/(K-1)) Σ (f_gl ⊕ f_k)，将全局节点与各先验节点特征逐元素相加后取平均
- **MSFD 损失 (Eq.19)**: 标准交叉熵 + λ 权重的簇分布交叉熵，优化特征空间分布

**训练设置 (Section 4.1.2)**: SGD 优化器 (lr=1×10⁻⁴, momentum=0.5, weight_decay=5×10⁻³)，batch_size=64，20 epochs。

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

### MIGCN 超参数

在 `configs/experiments_migcn.py` 中配置：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `migcn_num_regions` | 6 | K: 面部区域数 (le, re, no, lm, rm, gl) |
| `migcn_feature_dim` | 64 | D: 每区域特征维度 (论文 D=64) |
| `migcn_hidden_dim` | 128 | GCN 隐藏层维度 (论文 W1: 64→128) |
| `migcn_num_gcn_layers` | 2 | GCN 层数 (论文 l=2) |
| `migcn_num_clusters` | 10 | K-means 聚类数 C |
| `migcn_alpha` | 0.5 | 时间 EMA 衰减系数 α |
| `migcn_lr` | 1e-4 | 学习率 (论文: 1×10⁻⁴) |
| `migcn_momentum` | 0.5 | SGD 动量 (论文: 5×10⁻¹) |
| `migcn_weight_decay` | 5e-3 | 权重衰减 (论文: 5×10⁻³) |
| `migcn_lambda_msfd` | 0.1 | MSFD 损失权重 λ |
| `batch_size` | 64 | 批大小 (论文 B=64) |
| `epochs` | 20 | 训练轮数 (论文 20 epochs) |
| `crop_size` | 112 | 面部区域裁剪尺寸 (论文 112×112) |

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

@article{wei2025migcn,
  title={Prior knowledge-guided multi-information graph convolutional network for driver drowsiness detection},
  author={Wei, Feng and Yang, Jucheng and Wang, Yuan and Lin, Liang and Zhang, Haibin},
  journal={Expert Systems with Applications},
  volume={275},
  pages={127028},
  year={2025},
  publisher={Elsevier}
}
```

## License

MIT
