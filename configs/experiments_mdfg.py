"""
MDFG 对比实验配置

包含:
  - MDFG_Easy_KFold: easy 难度, 5-fold 交叉验证
  - MDFG_Hard_KFold: hard 难度, 5-fold 交叉验证
  - MDFG_Easy_LOSO: easy 难度, Leave-One-Subject-Out
  - MDFG_Hard_LOSO: hard 难度, Leave-One-Subject-Out

用法:
  python main.py --exp_name MDFG_Easy_KFold
  python main.py --exp_name MDFG_Hard_LOSO
"""

mdfg_experiments = {
    # ========================================================================
    # MDFG - Easy 难度 - 5-Fold 交叉验证
    # ========================================================================
    "MDFG_Easy_KFold": {
        # ======================================================================
        # 实验基本信息
        # ======================================================================
        "exp_name": "MDFG_Easy_KFold",
        "training_type": "mdfg",  # 训练类型标识

        # ======================================================================
        # 数据配置
        # ======================================================================
        # /data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original
        # /data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_mdfg
        # /root/autodl-tmp/shenxy/Data/DATA
        # /root/autodl-tmp/shenxy/Data/preprocess/MDFG-preprocess
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",  # Data_original 根目录 (需修改)
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_mdfg_easy",  # 预处理特征目录 (需修改)
        "difficulty": "easy",  # 难度: easy / hard

        # 预处理参数 (仅在预处理时需要)
        "fps": 30,  # 目标帧率
        "window_size": 1.0,  # 滑动窗口大小 (秒)
        "step_size": 0.5,  # 滑动窗口步长 (秒)
        "detector": "mediapipe",  # 人脸检测器: mediapipe / dlib
        "wavelet": "db4",  # 小波基函数
        "max_level": 3,  # 小波分解层数

        # ======================================================================
        # 验证策略配置
        # ======================================================================
        "validation_strategy": "k_fold",  # k_fold / loso
        "k_fold": 5,  # K 折数

        # 可选: 手动指定 fold 划分
        # fold_assignments: [
        #     {'fold_id': 1, 'val_subjects': [1, 2, 3, 4]},
        #     {'fold_id': 2, 'val_subjects': [5, 6, 7, 8]},
        #     ...
        # ],
        "fold_assignments": None,

        # 可选: 指定每个 fold 的验证集受试者
        # val_subject_ids_per_fold: {1: [1,2], 2: [3,4], ...},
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
        # 模型配置
        # ======================================================================
        "model_name": "mdfg_dnn",  # MDFG 使用 DNN_Net
        "num_classes": 2,  # 二分类: alert / sleepy

        # ======================================================================
        # Stage 1: HM-LSTM + SmallLoss 参数
        # ======================================================================
        "mdfg_hm_epochs": 1,  # HM-LSTM 训练 epoch 数 (原论文用 1 epoch)
        "mdfg_hm_lr": 0.001,  # HM-LSTM 学习率
        "mdfg_hm_wd": 1e-4,  # HM-LSTM 权重衰减
        "mdfg_hm_size_list": [32, 32, 32],  # HM-LSTM 各层隐藏单元数
        "mdfg_conf_ratio": 0.5,  # SmallLoss 可信样本比例

        # ======================================================================
        # Stage 2: GMM 细粒度标签参数
        # ======================================================================
        "mdfg_c0": 3,  # Alert 聚类数 (reRLDD: 3, reDROZY: 4)
        "mdfg_c1": 5,  # Fatigue 聚类数 (reRLDD: 5, reDROZY: 6)
        "mdfg_gmm_n0": 2,  # Alert 簇 GMM 分量数
        "mdfg_gmm_n1": 2,  # Fatigue 簇 GMM 分量数
        "mdfg_alphas": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],  # 疲劳分数级别

        # ======================================================================
        # Stage 3: DNN + Meta-Learning 参数
        # ======================================================================
        "mdfg_dnn_lr": 0.001,  # DNN 学习率
        "mdfg_dnn_wd": 1e-3,  # DNN 权重衰减
        "mdfg_n_pairs": 5,  # 元学习 pair 数

        # ======================================================================
        # 训练配置
        # ======================================================================
        "batch_size": 128,
        "epochs": 1000,  # Stage 3 训练 epoch 数
        "patience": 1000,  # 早停耐心值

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
        "swanlab_description": "MDFG Fatigue Detection - Easy - K-Fold",
    },

    # ========================================================================
    # MDFG - Hard 难度 - 5-Fold 交叉验证
    # ========================================================================
    "MDFG_Hard_KFold": {
        "exp_name": "MDFG_Hard_KFold",
        "training_type": "mdfg",
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_mdfg_hard",
        "difficulty": "hard",

        "fps": 30,
        "window_size": 1.0,
        "step_size": 0.5,
        "detector": "mediapipe",
        "wavelet": "db4",
        "max_level": 3,

        "validation_strategy": "k_fold",
        "k_fold": 5,
        "fold_assignments": None,
        # "val_subject_ids_per_fold": None,
        "val_subject_ids_per_fold": {
            1: ["1", "5", "14", "19"],
            2: ["2", "6", "10", "15"],
            3: ["7", "11", "16", "20"],
            4: ["3", "8", "12", "17"],
            5: ["4", "9", "13", "18"],
        },
        "test_subject_ids": None,

        "model_name": "mdfg_dnn",
        "num_classes": 2,

        "mdfg_hm_epochs": 1,
        "mdfg_hm_lr": 0.001,
        "mdfg_hm_wd": 1e-4,
        "mdfg_hm_size_list": [32, 32, 32],
        "mdfg_conf_ratio": 0.5,

        "mdfg_c0": 3,
        "mdfg_c1": 5,
        "mdfg_gmm_n0": 2,
        "mdfg_gmm_n1": 2,
        "mdfg_alphas": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],

        "mdfg_dnn_lr": 0.001,
        "mdfg_dnn_wd": 1e-3,
        "mdfg_n_pairs": 5,

        "batch_size": 128,
        "epochs": 1000,
        "patience": 1000,

        "device": "cuda:1",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        "use_swanlab": False,
        "swanlab_description": "MDFG Fatigue Detection - Hard - K-Fold",
    },

    # ========================================================================
    # MDFG - Easy 难度 - LOSO 验证
    # ========================================================================
    "MDFG_Easy_LOSO": {
        "exp_name": "MDFG_Easy_LOSO",
        "training_type": "mdfg",
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_mdfg_easy",
        "difficulty": "easy",

        "fps": 30,
        "window_size": 1.0,
        "step_size": 0.5,
        "detector": "mediapipe",
        "wavelet": "db4",
        "max_level": 3,

        "validation_strategy": "loso",
        "k_fold": 0,  # LOSO 不需要 k_fold
        "fold_assignments": None,
        "val_subject_ids_per_fold": None,
        "test_subject_ids": None,

        "model_name": "mdfg_dnn",
        "num_classes": 2,

        "mdfg_hm_epochs": 1,
        "mdfg_hm_lr": 0.001,
        "mdfg_hm_wd": 1e-4,
        "mdfg_hm_size_list": [32, 32, 32],
        "mdfg_conf_ratio": 0.5,

        "mdfg_c0": 3,
        "mdfg_c1": 5,
        "mdfg_gmm_n0": 2,
        "mdfg_gmm_n1": 2,
        "mdfg_alphas": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],

        "mdfg_dnn_lr": 0.001,
        "mdfg_dnn_wd": 1e-3,
        "mdfg_n_pairs": 5,

        "batch_size": 128,
        "epochs": 1000,
        "patience": 1000,

        "device": "cuda:3",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        "use_swanlab": False,
        "swanlab_description": "MDFG Fatigue Detection - Easy - LOSO",
    },

    # ========================================================================
    # MDFG - Hard 难度 - LOSO 验证
    # ========================================================================
    "MDFG_Hard_LOSO": {
        "exp_name": "MDFG_Hard_LOSO",
        "training_type": "mdfg",
        "data_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
        "feature_dir": "/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_mdfg_hard",
        "difficulty": "hard",

        "fps": 30,
        "window_size": 1.0,
        "step_size": 0.5,
        "detector": "mediapipe",
        "wavelet": "db4",
        "max_level": 3,

        "validation_strategy": "loso",
        "k_fold": 0,
        "fold_assignments": None,
        "val_subject_ids_per_fold": None,
        "test_subject_ids": None,

        "model_name": "mdfg_dnn",
        "num_classes": 2,

        "mdfg_hm_epochs": 1,
        "mdfg_hm_lr": 0.001,
        "mdfg_hm_wd": 1e-4,
        "mdfg_hm_size_list": [32, 32, 32],
        "mdfg_conf_ratio": 0.5,

        "mdfg_c0": 3,
        "mdfg_c1": 5,
        "mdfg_gmm_n0": 2,
        "mdfg_gmm_n1": 2,
        "mdfg_alphas": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],

        "mdfg_dnn_lr": 0.001,
        "mdfg_dnn_wd": 1e-3,
        "mdfg_n_pairs": 5,

        "batch_size": 128,
        "epochs": 1000,
        "patience": 1000,

        "device": "cuda:7",
        "seed": 42,
        "output_dir": "./result",
        "num_workers": 4,

        "use_swanlab": False,
        "swanlab_description": "MDFG Fatigue Detection - Hard - LOSO",
    },
}
