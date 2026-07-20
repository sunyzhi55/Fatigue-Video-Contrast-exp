"""
MIGCN 训练流水线

论文: Prior knowledge-guided multi-information graph convolutional network
      for driver drowsiness detection (ESWA 2025)

核心流程:
  1. 加载预提取的多源特征 (ResNet-18, K=6 区域, D=64)
  2. 按受试者划分 train/val (K-Fold 或 LOSO)
  3. 每个 epoch:
     a. K-means 聚类 → 类别信息
     b. 注意力 + 时间 + 均值增强 (MIRM)
     c. GCN + 融合 (MIGCN-F)
     d. 分类 + MSFD 损失

参考: Expert Systems With Applications 275 (2025) 127028
"""

import os
import gc
import csv
import copy
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, cohen_kappa_score)

from models.migcn_models import MIGCN

# 复用 MDFG pipeline 的 fold 构建和指标工具
from mdfg_pipeline import (_build_folds, compute_all_metrics,
                           _get_history_fieldnames, _init_history_csv,
                           _save_fold_metrics, _print_summary)


# ==============================================================================
# 单 Fold 训练
# ==============================================================================

def train_migcn_fold(train_features, train_labels, val_features, val_labels,
                     config, device, save_dir=None, fold_id=0,
                     history_writer=None, history_file_handle=None):
    """
    训练单个 fold 的 MIGCN

    Args:
        train_features: (N_train, K*D) 训练集多源特征
        train_labels: (N_train,) 训练集标签 (0=alert, 1=sleepy)
        val_features: (N_val, K*D) 验证集多源特征
        val_labels: (N_val,) 验证集标签
        config: 实验配置字典
        device: torch.device
        save_dir: 保存目录
        fold_id: 当前 fold 编号
        history_writer: CSV DictWriter
        history_file_handle: 文件句柄 (用于 flush)

    Returns:
        dict: 最佳 epoch 的训练集和验证集指标
    """
    print(f"\n{'=' * 60}")
    print(f"MIGCN 训练 Fold {fold_id}")
    print(f"{'=' * 60}")

    # 超参数
    num_regions = config.get('migcn_num_regions', 6)
    feature_dim = config.get('migcn_feature_dim', 64)
    num_classes = config.get('num_classes', 2)
    hidden_dim = config.get('migcn_hidden_dim', 128)
    num_gcn_layers = config.get('migcn_num_gcn_layers', 2)
    num_clusters = config.get('migcn_num_clusters', 10)
    alpha = config.get('migcn_alpha', 0.5)
    lr = config.get('migcn_lr', 1e-4)
    momentum = config.get('migcn_momentum', 0.5)
    weight_decay = config.get('migcn_weight_decay', 5e-3)
    num_epochs = config.get('epochs', 20)
    batch_size = config.get('batch_size', 64)
    lambda_msfd = config.get('migcn_lambda_msfd', 0.1)

    # 转为 tensor
    train_X = torch.tensor(train_features, dtype=torch.float32)
    train_y = torch.tensor(train_labels, dtype=torch.long)
    val_X = torch.tensor(val_features, dtype=torch.float32)
    val_y = torch.tensor(val_labels, dtype=torch.long)

    print(f"  训练集: {len(train_labels)} 样本 "
          f"(Alert: {np.sum(train_labels == 0)}, Sleepy: {np.sum(train_labels == 1)})")
    print(f"  验证集: {len(val_labels)} 样本 "
          f"(Alert: {np.sum(val_labels == 0)}, Sleepy: {np.sum(val_labels == 1)})")
    print(f"  特征维度: K={num_regions}, D={feature_dim}, K*D={num_regions * feature_dim}")
    print(f"  GCN: {num_gcn_layers} layers, hidden_dim={hidden_dim}")
    print(f"  K-means clusters: {num_clusters}")
    print(f"  Optimizer: SGD (lr={lr}, momentum={momentum}, wd={weight_decay})")
    print(f"  Epochs: {num_epochs}, Batch size: {batch_size}")
    print(f"  MSFD loss weight: λ={lambda_msfd}")

    # 构建模型
    model = MIGCN(
        num_regions=num_regions,
        feature_dim=feature_dim,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        num_gcn_layers=num_gcn_layers,
        num_clusters=num_clusters,
        alpha=alpha,
    ).to(device)

    # 论文 Section 4.1.2: SGD, lr=1e-4, momentum=0.5, weight_decay=5e-3
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                          weight_decay=weight_decay)

    # 损失函数
    ce_criterion = nn.CrossEntropyLoss()
    msfd_criterion = nn.CrossEntropyLoss()

    # DataLoader
    train_dataset = TensorDataset(train_X, train_y)
    val_dataset = TensorDataset(val_X, val_y)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # 训练循环
    best_val_bal_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_train_metrics = None
    best_val_metrics = None
    best_conf_matrix = None
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        model.reset_temporal_buffer()

        # 每个 epoch 开始时重新 K-means 聚类
        model.fit_clusters(train_X)

        correct = 0
        total_loss_sum = 0.0
        n_batches = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits, cluster_logits = model(inputs, apply_temporal=True)

            # 主分类损失
            cls_loss = ce_criterion(logits, targets)

            # MSFD 损失 (论文 Eq.19): 簇分布交叉熵
            # 用簇分配作为软标签
            cluster_labels = model.mirm.get_cluster_labels(inputs)
            msfd_loss = msfd_criterion(cluster_logits, cluster_labels)

            loss = cls_loss + lambda_msfd * msfd_loss
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            pred = logits.argmax(dim=1)
            correct += int((pred == targets).sum().item())
            total_loss_sum += loss.item()
            n_batches += 1

        train_acc = correct / max(1, len(train_loader.dataset))
        avg_loss = total_loss_sum / max(1, n_batches)

        # ── 验证 ──
        model.eval()
        all_preds = []
        all_probs = []
        all_true = []
        val_loss_total = 0.0

        with torch.no_grad():
            for v_inputs, v_targets in val_loader:
                v_inputs = v_inputs.to(device)
                v_targets = v_targets.to(device)
                v_logits, _ = model(v_inputs, apply_temporal=False)
                v_loss = ce_criterion(v_logits, v_targets)
                val_loss_total += v_loss.item()

                probs = torch.softmax(v_logits, dim=1)
                pred = v_logits.argmax(dim=1)
                all_preds.extend(pred.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                all_true.extend(v_targets.cpu().numpy())

        all_true = np.array(all_true)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)

        # 训练集指标
        train_all_preds = []
        train_all_true = []
        train_all_probs = []
        with torch.no_grad():
            for t_inputs, t_targets in DataLoader(train_dataset, batch_size=batch_size, shuffle=False):
                t_inputs = t_inputs.to(device)
                t_logits, _ = model(t_inputs, apply_temporal=False)
                t_probs = torch.softmax(t_logits, dim=1)
                t_pred = t_logits.argmax(dim=1)
                train_all_preds.extend(t_pred.cpu().numpy())
                train_all_probs.extend(t_probs[:, 1].cpu().numpy())
                train_all_true.extend(t_targets.numpy())

        train_all_true = np.array(train_all_true)
        train_all_preds = np.array(train_all_preds)
        train_all_probs = np.array(train_all_probs)

        train_metrics = compute_all_metrics(train_all_true, train_all_preds, train_all_probs)
        val_metrics = compute_all_metrics(all_true, all_preds, all_probs)

        # 记录 history
        history_row = {
            'fold': fold_id,
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'train_accuracy': train_metrics['Accuracy'],
            'train_precision': train_metrics['Precision'],
            'train_recall': train_metrics['Recall'],
            'train_specificity': train_metrics['Specificity'],
            'train_f1': train_metrics['F1'],
            'train_auc': train_metrics['AUC'],
            'train_kappa': train_metrics['CohenKappa'],
            'train_TN': train_metrics['TN'],
            'train_FP': train_metrics['FP'],
            'train_FN': train_metrics['FN'],
            'train_TP': train_metrics['TP'],
            'val_loss': val_loss_total / max(1, len(val_loader)),
            'val_accuracy': val_metrics['Accuracy'],
            'val_precision': val_metrics['Precision'],
            'val_recall': val_metrics['Recall'],
            'val_specificity': val_metrics['Specificity'],
            'val_f1': val_metrics['F1'],
            'val_auc': val_metrics['AUC'],
            'val_kappa': val_metrics['CohenKappa'],
            'val_TN': val_metrics['TN'],
            'val_FP': val_metrics['FP'],
            'val_FN': val_metrics['FN'],
            'val_TP': val_metrics['TP'],
        }

        if history_writer:
            history_writer.writerow(history_row)
            if history_file_handle:
                history_file_handle.flush()

        # 模型选择: Balanced Accuracy = (Recall + Specificity) / 2
        val_bal_acc = (val_metrics['Recall'] + val_metrics['Specificity']) / 2.0
        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_val_f1 = val_metrics['F1']
            best_epoch = epoch + 1
            best_train_metrics = copy.deepcopy(train_metrics)
            best_val_metrics = copy.deepcopy(val_metrics)
            best_conf_matrix = confusion_matrix(all_true, all_preds, labels=[0, 1])
            best_state = copy.deepcopy(model.state_dict())

            if save_dir:
                model_path = Path(save_dir) / f'migcn_best_model_fold{fold_id}.pth'
                torch.save(model.state_dict(), str(model_path))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch [{epoch + 1}/{num_epochs}] "
                  f"Loss={avg_loss:.4f} TrainAcc={train_metrics['Accuracy']:.4f} "
                  f"F1={train_metrics['F1']:.4f} | "
                  f"ValLoss={val_loss_total / max(1, len(val_loader)):.4f} "
                  f"Acc={val_metrics['Accuracy']:.4f} F1={val_metrics['F1']:.4f}")

        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()

    print(f"\n  Best Fold {fold_id}: Epoch {best_epoch}, "
          f"Val BalAcc={best_val_bal_acc:.4f}, F1={best_val_f1:.4f}")

    return {
        'best_epoch': best_epoch,
        'best_train_metrics': best_train_metrics,
        'best_val_metrics': best_val_metrics,
        'best_conf_matrix': best_conf_matrix,
        'best_state': best_state,
    }


# ==============================================================================
# 测试集评估
# ==============================================================================

def evaluate_migcn_test_set(all_fold_results, test_features, test_labels,
                             config, device, save_dir):
    """
    使用每个 fold 保存的最佳模型在测试集上评估
    """
    print("\n" + "=" * 60)
    print("MIGCN 测试集评估")
    print("=" * 60)

    num_regions = config.get('migcn_num_regions', 6)
    feature_dim = config.get('migcn_feature_dim', 64)
    num_classes = config.get('num_classes', 2)
    hidden_dim = config.get('migcn_hidden_dim', 128)
    num_gcn_layers = config.get('migcn_num_gcn_layers', 2)
    num_clusters = config.get('migcn_num_clusters', 10)
    alpha = config.get('migcn_alpha', 0.5)
    batch_size = config.get('batch_size', 64)

    test_X = torch.tensor(test_features, dtype=torch.float32)
    test_y = torch.tensor(test_labels, dtype=torch.long)
    test_dataset = TensorDataset(test_X, test_y)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    test_results = []

    for fold_id, result in sorted(all_fold_results.items()):
        model_path = Path(save_dir) / f'fold_{fold_id}' / f'migcn_best_model_fold{fold_id}.pth'
        if not model_path.exists():
            print(f"  Fold {fold_id} 模型不存在, 跳过")
            continue

        model = MIGCN(
            num_regions=num_regions, feature_dim=feature_dim,
            num_classes=num_classes, hidden_dim=hidden_dim,
            num_gcn_layers=num_gcn_layers, num_clusters=num_clusters,
            alpha=alpha,
        ).to(device)
        model.load_state_dict(
            torch.load(str(model_path), map_location=device, weights_only=True)
        )
        model.eval()

        all_preds, all_probs, all_true = [], [], []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(device)
                logits, _ = model(inputs, apply_temporal=False)
                probs = torch.softmax(logits, dim=1)
                pred = logits.argmax(dim=1)
                all_preds.extend(pred.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                all_true.extend(targets.numpy())

        all_true = np.array(all_true)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)

        metrics = compute_all_metrics(all_true, all_preds, all_probs)
        test_results.append({'fold': fold_id, **metrics})
        print(f"  Fold {fold_id}: Acc={metrics['Accuracy']:.4f}, "
              f"F1={metrics['F1']:.4f}, AUC={metrics['AUC']:.4f}")

    # 保存测试集结果
    if test_results:
        test_file = str(Path(save_dir) / 'test_metrics.csv')
        fieldnames = ['fold', 'Accuracy', 'Precision', 'Recall', 'Specificity',
                      'F1', 'AUC', 'CohenKappa', 'TN', 'FP', 'FN', 'TP']
        with open(test_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in test_results:
                formatted = {'fold': row['fold']}
                for k in fieldnames[1:]:
                    if k in ['TN', 'FP', 'FN', 'TP']:
                        formatted[k] = row.get(k, 0)
                    else:
                        formatted[k] = f"{row.get(k, 0):.4f}"
                writer.writerow(formatted)

            mean_row = {'fold': 'mean'}
            std_row = {'fold': 'std'}
            for k in fieldnames[1:]:
                vals = [r.get(k, 0) for r in test_results]
                if k in ['TN', 'FP', 'FN', 'TP']:
                    mean_row[k] = f"{np.mean(vals):.1f}"
                    std_row[k] = f"{np.std(vals):.1f}"
                else:
                    mean_row[k] = f"{np.mean(vals):.4f}"
                    std_row[k] = f"{np.std(vals):.4f}"
            writer.writerow(mean_row)
            writer.writerow(std_row)

        print(f"\n  测试集指标已保存到: {test_file}")


# ==============================================================================
# 完整实验入口
# ==============================================================================

def run_migcn_experiment(features, labels, subjects, config, device, save_dir):
    """
    运行完整 MIGCN 实验 (K-Fold 或 LOSO)

    Args:
        features: (N, K*D) 全部多源特征
        labels: (N,) 全部标签
        subjects: (N,) 受试者 ID
        config: 实验配置字典
        device: torch.device
        save_dir: 保存目录

    Returns:
        dict: 所有 fold 的结果
    """
    validation_strategy = config.get('validation_strategy', 'k_fold')
    k_fold = config.get('k_fold', 5)
    fold_assignments = config.get('fold_assignments', None)
    test_subject_ids = config.get('test_subject_ids', None)
    val_subject_ids_per_fold = config.get('val_subject_ids_per_fold', None)

    unique_subjects = sorted(set(subjects))
    print(f"\n{'=' * 70}")
    print(f"MIGCN 实验: {config.get('exp_name', 'MIGCN')}")
    print(f"验证策略: {validation_strategy}")
    print(f"受试者: {unique_subjects} ({len(unique_subjects)} 个)")
    print(f"难度: {config.get('difficulty', 'easy')}")
    print(f"{'=' * 70}")

    # 确定测试集
    test_mask = None
    test_features, test_labels, test_subjects = None, None, None
    if test_subject_ids:
        test_mask = np.isin(subjects.astype(np.int64),
                            np.array(test_subject_ids, dtype=np.int64))
        test_features = features[test_mask]
        test_labels = labels[test_mask]
        test_subjects = subjects[test_mask]
        print(f"测试集: {np.sum(test_mask)} 样本, 受试者 {test_subject_ids}")

    train_val_mask = ~test_mask if test_mask is not None else np.ones(len(subjects), dtype=bool)
    tv_features = features[train_val_mask]
    tv_labels = labels[train_val_mask]
    tv_subjects = subjects[train_val_mask]
    tv_unique_subjects = sorted(set(tv_subjects))

    # 构建 fold 划分
    folds = _build_folds(
        tv_unique_subjects, validation_strategy, k_fold,
        fold_assignments, val_subject_ids_per_fold
    )

    # 初始化 CSV
    fold_metrics_file = str(Path(save_dir) / 'fold_metrics.csv')
    all_fold_results = {}

    for fold_info in folds:
        fold_id = fold_info['fold_id']
        val_sids = fold_info['val_subjects']
        train_sids = fold_info['train_subjects']

        # 划分数据
        train_mask = np.isin(tv_subjects.astype(np.int64),
                             np.array(train_sids, dtype=np.int64))
        val_mask = np.isin(tv_subjects.astype(np.int64),
                           np.array(val_sids, dtype=np.int64))

        fold_train_features = tv_features[train_mask]
        fold_train_labels = tv_labels[train_mask]
        fold_val_features = tv_features[val_mask]
        fold_val_labels = tv_labels[val_mask]

        if len(fold_train_labels) == 0 or len(fold_val_labels) == 0:
            print(f"  Fold {fold_id}: 训练集或验证集为空, 跳过")
            continue

        # 每个 fold 单独的 history 文件
        history_file = str(Path(save_dir) / f'history_fold{fold_id}.csv')
        _init_history_csv(history_file)

        fold_save_dir = str(Path(save_dir) / f'fold_{fold_id}')
        Path(fold_save_dir).mkdir(parents=True, exist_ok=True)

        with open(history_file, 'a', newline='') as hf:
            history_writer = csv.DictWriter(hf, fieldnames=_get_history_fieldnames())

            fold_result = train_migcn_fold(
                fold_train_features, fold_train_labels,
                fold_val_features, fold_val_labels,
                config, device,
                save_dir=fold_save_dir,
                fold_id=fold_id,
                history_writer=history_writer,
                history_file_handle=hf,
            )
            all_fold_results[fold_id] = fold_result

    # 保存 fold_metrics.csv
    _save_fold_metrics(all_fold_results, fold_metrics_file, config)

    # 测试集评估
    if test_features is not None:
        evaluate_migcn_test_set(all_fold_results, test_features, test_labels,
                                config, device, save_dir)

    # 打印汇总
    _print_summary(all_fold_results)

    return all_fold_results
