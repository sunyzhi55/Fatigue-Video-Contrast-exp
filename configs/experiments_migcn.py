"""
MIGCN 对比实验配置

Prior Knowledge-Guided Multi-Information Graph Convolutional Network
for Driver Drowsiness Detection (ESWA 2025)

包含:
  - MIGCN_Easy_KFold: easy 难度, 5-fold 交叉验证
  - MIGCN_Hard_KFold: hard 难度, 5-fold 交叉验证
  - MIGCN_Easy_LOSO:  easy 难度, Leave-One-Subject-Out
  - MIGCN_Hard_LOSO:  hard 难度, Leave-One-Subject-Out

用法:
  python main.py --exp_name MIGCN_Easy_KFold
  python main.py --exp_name MIGCN_Hard_LOSO
"""

migcn_experiments = {
    # ========================================================================
    # MIGCN - Easy 难度 - 5-Fold 交叉验证
    # ========================================================================
    "MIGCN_Easy_KFold": {
        # ======================================================================
        # 实验基本信息
        # ======================================================================
        "exp_name": "MIGCN_Easy_KFold",
        "training_type": "migcn",  # 训练类型标识

        # ======================================================================
        # 数据配置
        # ======================================================================
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_migcn_easy",
        "difficulty": "easy",  # 难度: easy / hard

        # 预处理参数 (仅在预处理时需要)
        "fps": 30,             # 目标帧率
        "window_size": 1.0,    # 滑动窗口大小 (秒), 论文: 匹配帧率
        "crop_size": 112,      # 面部区域裁剪尺寸 (论文: 112×112×3)
        "detector": "mediapipe",  # 人脸检测器: mediapipe / dlib

        # ======================================================================
        # 验证策略配置
        # ======================================================================
        "validation_strategy": "k_fold",  # k_fold / loso
        "k_fold": 5,  # K 折数

        # 可选: 手动指定 fold 划分
        "fold_assignments": None,

        # 可选: 指定每个 fold 的验证集受试者
        "val_subject_ids_per_fold": {
            1: ["1", "5", "14", "19"],
            2: ["2", "6", "10", "15"],
            3: ["7", "11", "16", "20"],
            4: ["3", "8", "12", "17"],
            5: ["4", "9", "13", "18"],
        },

        # 可选: 指定测试集受试者 (None 表示无独立测试集)
        "test_subject_ids": None,

        # ======================================================================
        # MIGCN 模型配置 (论文 Section 4.1.2)
        # ======================================================================
        "model_name": "migcn",
        "num_classes": 2,                  # 二分类: alert / sleepy
        "migcn_num_regions": 6,            # K: 面部区域数 (le, re, no, lm, rm, gl)
        "migcn_feature_dim": 64,           # D: 每区域特征维度 (论文 D=64)
        "migcn_hidden_dim": 128,           # GCN 隐藏层维度 (论文 W1: 64×128)
        "migcn_num_gcn_layers": 2,         # GCN 层数 (论文 l=2)
        "migcn_num_clusters": 10,          # K-means 聚类数 C
        "migcn_alpha": 0.5,                # 时间 EMA 衰减系数 α

        # ======================================================================
        # 训练配置 (论文 Section 4.1.2)
        # ======================================================================
        "migcn_lr": 1e-4,                  # 初始学习率 (论文: 1×10^-4)
        "migcn_momentum": 0.5,             # SGD 动量 (论文: 5×10^-1)
        "migcn_weight_decay": 5e-3,        # 权重衰减 (论文: 5×10^-3)
        "migcn_lambda_msfd": 0.1,          # MSFD 损失权重 λ
        "batch_size": 64,                  # 批大小 (论文: B=64)
        "epochs": 1000,                      # 训练轮数 (论文: 20 epochs)
        "patience": 1000,                    # 早停耐心值

        # ======================================================================
        # 系统配置
        # ======================================================================
        "device": "cuda:0",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        # ======================================================================
        # SwanLab (可选)
        # ======================================================================
        "use_swanlab": False,
        "swanlab_description": "MIGCN Fatigue Detection - Easy - K-Fold",
    },

    # ========================================================================
    # MIGCN - Hard 难度 - 5-Fold 交叉验证
    # ========================================================================
    "MIGCN_Hard_KFold": {
        "exp_name": "MIGCN_Hard_KFold",
        "training_type": "migcn",
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_migcn_hard",
        "difficulty": "hard",

        "fps": 30,
        "window_size": 1.0,
        "crop_size": 112,
        "detector": "mediapipe",

        "validation_strategy": "k_fold",
        "k_fold": 5,
        "fold_assignments": None,
        "val_subject_ids_per_fold": {
            1: ["1", "5", "14", "19"],
            2: ["2", "6", "10", "15"],
            3: ["7", "11", "16", "20"],
            4: ["3", "8", "12", "17"],
            5: ["4", "9", "13", "18"],
        },
        "test_subject_ids": None,

        "model_name": "migcn",
        "num_classes": 2,
        "migcn_num_regions": 6,
        "migcn_feature_dim": 64,
        "migcn_hidden_dim": 128,
        "migcn_num_gcn_layers": 2,
        "migcn_num_clusters": 10,
        "migcn_alpha": 0.5,

        "migcn_lr": 1e-4,
        "migcn_momentum": 0.5,
        "migcn_weight_decay": 5e-3,
        "migcn_lambda_msfd": 0.1,
        "batch_size": 64,
        "epochs": 1000,
        "patience": 1000,

        "device": "cuda:1",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        "use_swanlab": False,
        "swanlab_description": "MIGCN Fatigue Detection - Hard - K-Fold",
    },

    # ========================================================================
    # MIGCN - Easy 难度 - LOSO 验证
    # ========================================================================
    "MIGCN_Easy_LOSO": {
        "exp_name": "MIGCN_Easy_LOSO",
        "training_type": "migcn",
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_migcn_easy",
        "difficulty": "easy",

        "fps": 30,
        "window_size": 1.0,
        "crop_size": 112,
        "detector": "mediapipe",

        "validation_strategy": "loso",
        "k_fold": 0,  # LOSO 不需要 k_fold
        "fold_assignments": None,
        "val_subject_ids_per_fold": None,
        "test_subject_ids": None,

        "model_name": "migcn",
        "num_classes": 2,
        "migcn_num_regions": 6,
        "migcn_feature_dim": 64,
        "migcn_hidden_dim": 128,
        "migcn_num_gcn_layers": 2,
        "migcn_num_clusters": 10,
        "migcn_alpha": 0.5,

        "migcn_lr": 1e-4,
        "migcn_momentum": 0.5,
        "migcn_weight_decay": 5e-3,
        "migcn_lambda_msfd": 0.1,
        "batch_size": 64,
        "epochs": 1000,
        "patience": 1000,

        "device": "cuda:3",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        "use_swanlab": False,
        "swanlab_description": "MIGCN Fatigue Detection - Easy - LOSO",
    },

    # ========================================================================
    # MIGCN - Hard 难度 - LOSO 验证
    # ========================================================================
    "MIGCN_Hard_LOSO": {
        "exp_name": "MIGCN_Hard_LOSO",
        "training_type": "migcn",
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_migcn_hard",
        "difficulty": "hard",

        "fps": 30,
        "window_size": 1.0,
        "crop_size": 112,
        "detector": "mediapipe",

        "validation_strategy": "loso",
        "k_fold": 0,
        "fold_assignments": None,
        "val_subject_ids_per_fold": None,
        "test_subject_ids": None,

        "model_name": "migcn",
        "num_classes": 2,
        "migcn_num_regions": 6,
        "migcn_feature_dim": 64,
        "migcn_hidden_dim": 128,
        "migcn_num_gcn_layers": 2,
        "migcn_num_clusters": 10,
        "migcn_alpha": 0.5,

        "migcn_lr": 1e-4,
        "migcn_momentum": 0.5,
        "migcn_weight_decay": 5e-3,
        "migcn_lambda_msfd": 0.1,
        "batch_size": 64,
        "epochs": 1000,
        "patience": 1000,

        "device": "cuda:7",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        "use_swanlab": False,
        "swanlab_description": "MIGCN Fatigue Detection - Hard - LOSO",
    },
}
