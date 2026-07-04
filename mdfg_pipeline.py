"""
MDFG 三阶段训练流水线
Stage 1: HM-LSTM + SmallLoss → 可信样本提取
Stage 2: KMeans + GMM → 细粒度标签生成
Stage 3: DNN + Meta-Learning → 最终分类训练

支持 K-fold 和 LOSO 验证策略

参考: MDFG: Multi-Dimensional Fine-Grained Modeling for Fatigue Detection (AAAI 2025)
"""

import os
import gc
import json
import csv
import copy
import time
import random
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, cohen_kappa_score)
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal
from collections import Counter

from models.mdfg_models import (HM_Net, DNN_Net, construct_meta_batch,
                                meta_learning_loss, get_minority_majority_classes)


# ==============================================================================
# 工具函数
# ==============================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def unison_shuffled_copies(a, b):
    p = np.random.permutation(len(a))
    return a[p], b[p]


def normalize_features(train_data, val_data, test_data=None):
    """Per-feature z-score normalization"""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_norm = scaler.fit_transform(train_data)
    val_norm = scaler.transform(val_data)
    test_norm = scaler.transform(test_data) if test_data is not None else None
    return train_norm, val_norm, test_norm


def compute_all_metrics(y_true, y_pred, y_prob=None):
    """
    计算完整指标集

    Returns:
        dict: 包含 Accuracy, Precision, Recall, Specificity, F1, AUC, CohenKappa,
              以及混淆矩阵四值 (TN, FP, FN, TP)
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
        'Recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
        'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        'F1': f1_score(y_true, y_pred, average='binary', zero_division=0),
        'CohenKappa': cohen_kappa_score(y_true, y_pred),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }

    if y_prob is not None:
        try:
            metrics['AUC'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['AUC'] = 0.0
    else:
        metrics['AUC'] = 0.0

    return metrics


# ==============================================================================
# Stage 1: HM-LSTM + SmallLoss 可信样本提取
# ==============================================================================

def stage1_extract_confident_samples(features, labels, config, device, save_dir=None):
    """
    Stage 1: 训练 HM-LSTM 1 epoch, 用 SmallLoss 提取可信样本

    Args:
        features: (N, F) 训练集特征
        labels: (N,) 训练集标签 (0=alert, 1=fatigue)
        config: 配置字典
        device: torch.device
        save_dir: 保存目录

    Returns:
        dict: {
            'clean0': clean alert samples,
            'clean1': clean fatigue samples,
            'remaining0': remaining alert samples,
            'remaining1': remaining fatigue samples,
            'normalize_all': 归一化后的全部训练数据
        }
    """
    print("\n" + "=" * 60)
    print("Stage 1: HM-LSTM + SmallLoss 可信样本提取")
    print("=" * 60)

    F_dim = features.shape[1]
    conf_ratio = config.get('mdfg_conf_ratio', 0.5)
    hm_epochs = config.get('mdfg_hm_epochs', 1)
    hm_lr = config.get('mdfg_hm_lr', 0.001)
    hm_wd = config.get('mdfg_hm_wd', 1e-4)
    size_list = config.get('mdfg_hm_size_list', [32, 32, 32])

    # 重塑为 HM-LSTM 格式: (N, 1, F)
    X = features.reshape(-1, 1, F_dim).astype(np.float32)
    y = labels.copy()

    # 归一化
    mean = np.mean(X[:, :, :], axis=(0, 1), keepdims=True)
    std = np.std(X[:, :, :], axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mean) / std
    normalize_all = X.reshape(-1, F_dim).copy()

    # Shuffle
    X, y = unison_shuffled_copies(X, y)

    # DataLoader
    batch_size = config.get('batch_size', 32)
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32),
                            torch.tensor(y, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # 构建 HM-LSTM
    model = HM_Net(a=1.0, size_list=size_list, dict_size=2,
                   embed_size=F_dim, seq_len=1, device=str(device))
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=hm_lr, weight_decay=hm_wd)
    criterion = nn.CrossEntropyLoss()

    # 训练指定 epoch
    model.train()
    for epoch in range(hm_epochs):
        correct = 0
        total_loss = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            hidden = model.init_hidden(len(inputs))
            optimizer.zero_grad()
            output = model(inputs, hidden)
            loss = criterion(output, targets.long())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            pred = output.argmax(dim=1)
            correct += int((pred == targets).sum())
            total_loss += loss.item()
        print(f"  HM-LSTM Epoch {epoch + 1}/{hm_epochs}, "
              f"Loss: {total_loss / len(loader):.4f}, "
              f"Acc: {correct / len(dataset):.4f}")

    # SmallLoss: 计算 per-sample loss
    print("  计算 per-sample loss...")
    model.eval()
    ce_none = nn.CrossEntropyLoss(reduction='none')
    all_losses = []
    all_labels = []
    all_inputs = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            hidden = model.init_hidden(len(inputs))
            output = model(inputs, hidden)
            loss = ce_none(output, targets.long())
            all_losses.extend(loss.cpu().numpy().tolist())
            all_labels.extend(targets.cpu().numpy().tolist())
            all_inputs.extend(inputs.cpu().numpy())

    all_losses = np.array(all_losses)
    all_labels = np.array(all_labels)
    all_inputs = np.array(all_inputs)

    # 按类分别选 top ratio
    mask_0 = (all_labels == 0)
    mask_1 = (all_labels == 1)

    # Class 0
    loss0 = all_losses[mask_0]
    inputs0 = all_inputs[mask_0]
    sorted_idx0 = np.argsort(loss0)
    n_clean0 = int(len(sorted_idx0) * conf_ratio)
    clean0 = inputs0[sorted_idx0[:n_clean0]].reshape(-1, F_dim)
    remaining0 = np.delete(inputs0, sorted_idx0[:n_clean0], axis=0).reshape(-1, F_dim)

    # Class 1
    loss1 = all_losses[mask_1]
    inputs1 = all_inputs[mask_1]
    sorted_idx1 = np.argsort(loss1)
    n_clean1 = int(len(sorted_idx1) * conf_ratio)
    clean1 = inputs1[sorted_idx1[:n_clean1]].reshape(-1, F_dim)
    remaining1 = np.delete(inputs1, sorted_idx1[:n_clean1], axis=0).reshape(-1, F_dim)

    print(f"  Clean0: {clean0.shape}, Clean1: {clean1.shape}")
    print(f"  Remaining0: {remaining0.shape}, Remaining1: {remaining1.shape}")

    # 保存中间结果
    if save_dir:
        stage1_dir = Path(save_dir) / 'stage1_confident'
        stage1_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(stage1_dir / 'clean0.npy'), clean0)
        np.save(str(stage1_dir / 'clean1.npy'), clean1)
        np.save(str(stage1_dir / 'remaining0.npy'), remaining0)
        np.save(str(stage1_dir / 'remaining1.npy'), remaining1)
        np.save(str(stage1_dir / 'normalize_all.npy'), normalize_all)

    return {
        'clean0': clean0,
        'clean1': clean1,
        'remaining0': remaining0,
        'remaining1': remaining1,
        'normalize_all': normalize_all,
    }


# ==============================================================================
# Stage 2: GMM 细粒度标签生成
# ==============================================================================

def stage2_gmm_fine_grained_labels(stage1_result, config, save_dir=None):
    """
    Stage 2: KMeans 聚类 + GMM 拟合 + 合成中间态分布 + 分配细粒度疲劳分数

    Args:
        stage1_result: Stage 1 输出
        config: 配置字典
        save_dir: 保存目录

    Returns:
        dict: {
            'train_fg_labels': 训练集细粒度标签 (N_train,)
            'alphas': 所有 alpha 级别
        }
    """
    print("\n" + "=" * 60)
    print("Stage 2: KMeans + GMM 细粒度标签生成")
    print("=" * 60)

    clean0 = stage1_result['clean0']
    clean1 = stage1_result['clean1']
    normalize_all = stage1_result['normalize_all']

    F_dim = clean0.shape[1]
    c0 = config.get('mdfg_c0', 3)  # alert 聚类数
    c1 = config.get('mdfg_c1', 5)  # fatigue 聚类数
    n_components_0 = config.get('mdfg_gmm_n0', 2)
    n_components_1 = config.get('mdfg_gmm_n1', 2)
    alphas = config.get('mdfg_alphas', [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1])

    # 调整聚类数 (如果样本不够)
    c0 = min(c0, max(1, len(clean0) // 5))
    c1 = min(c1, max(1, len(clean1) // 5))
    n_components_0 = min(n_components_0, max(1, len(clean0) // (c0 * 3)))
    n_components_1 = min(n_components_1, max(1, len(clean1) // (c1 * 3)))

    print(f"  c0={c0}, c1={c1}, GMM components: {n_components_0}, {n_components_1}")

    # KMeans 聚类
    kmeans0 = KMeans(n_clusters=c0, init='k-means++', random_state=42, n_init=10)
    labels0 = kmeans0.fit_predict(clean0)
    kmeans1 = KMeans(n_clusters=c1, init='k-means++', random_state=42, n_init=10)
    labels1 = kmeans1.fit_predict(clean1)

    # GMM 拟合每个聚类
    gmm_models0 = {}
    for i in range(c0):
        cluster_data = clean0[labels0 == i]
        nc = min(n_components_0, max(1, len(cluster_data) // 3))
        gmm_models0[i] = GaussianMixture(n_components=nc, random_state=42,
                                         covariance_type='full', reg_covar=1e-4).fit(cluster_data)

    gmm_models1 = {}
    for i in range(c1):
        cluster_data = clean1[labels1 == i]
        nc = min(n_components_1, max(1, len(cluster_data) // 3))
        gmm_models1[i] = GaussianMixture(n_components=nc, random_state=42,
                                         covariance_type='full', reg_covar=1e-4).fit(cluster_data)

    # 合成中间态分布
    combined_weights = []
    combined_means = []
    combined_covariances = []

    for i in range(c0):
        gmm0 = gmm_models0[i]
        max_idx0 = np.argmax(gmm0.weights_)
        w0, m0, cov0 = gmm0.weights_[max_idx0], gmm0.means_[max_idx0], gmm0.covariances_[max_idx0]

        for j in range(c1):
            gmm1 = gmm_models1[j]
            max_idx1 = np.argmax(gmm1.weights_)
            w1, m1, cov1 = gmm1.weights_[max_idx1], gmm1.means_[max_idx1], gmm1.covariances_[max_idx1]

            for alpha in alphas:
                beta = 1 - alpha
                combined_weights.append((beta, alpha))
                combined_means.append((m0, m1))
                combined_covariances.append((cov0, cov1))

    combined_weights = np.array(combined_weights)
    combined_means = np.array(combined_means)
    combined_covariances = np.array(combined_covariances)

    print(f"  合成 {len(combined_means)} 个中间态分布")

    # 为所有训练样本分配细粒度分数
    all_fg_labels = _assign_fine_grained_labels(
        normalize_all, alphas, combined_means, combined_covariances, combined_weights
    )

    # 统计
    count = Counter(all_fg_labels)
    total = len(all_fg_labels)
    print(f"  细粒度标签分布:")
    for alpha_val in sorted(count.keys()):
        print(f"    alpha={alpha_val:.1f}: {count[alpha_val]} ({count[alpha_val] / total:.1%})")

    if save_dir:
        stage2_dir = Path(save_dir) / 'stage2_fine_grained'
        stage2_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(stage2_dir / 'train_fg_labels.npy'), np.array(all_fg_labels))

    return {
        'train_fg_labels': np.array(all_fg_labels),
        'alphas': alphas,
    }


def _assign_fine_grained_labels(samples, alphas, component_means,
                                component_covariances, component_weights):
    """为样本分配细粒度疲劳分数 (最大似然匹配)"""
    n_samples = samples.shape[0]
    n_components = len(component_means)

    log_probs = np.zeros((n_samples, n_components))

    for idx, (means, covariances, weights) in enumerate(
            zip(component_means, component_covariances, component_weights)):
        mean0, mean1 = means
        cov0, cov1 = covariances
        beta, alpha = weights

        combined_mean = beta * mean0 + alpha * mean1
        combined_cov = beta * beta * cov0 + alpha * alpha * cov1

        # 确保协方差矩阵正定
        combined_cov = combined_cov + np.eye(combined_cov.shape[0]) * 1e-6

        try:
            combined_pdf = multivariate_normal(mean=combined_mean, cov=combined_cov,
                                               allow_singular=True).pdf(samples)
            log_probs[:, idx] = np.log(combined_pdf + 1e-10)
        except Exception:
            log_probs[:, idx] = -1e10

    best_indices = np.argmax(log_probs, axis=1)
    result = [alphas[i % len(alphas)] for i in best_indices]

    return result


# ==============================================================================
# Stage 3: DNN + Meta-Learning 训练
# ==============================================================================

def stage3_train_dnn(train_features, train_labels, train_fg_labels,
                     val_features, val_labels, config, device, save_dir=None,
                     fold_id=0, history_writer=None, history_file_handle=None):
    """
    Stage 3: DNN + Meta-Learning 训练

    使用细粒度标签作为样本权重: 疲劳分数越接近 0.5 (边界) 的样本权重越高,
    这些"困难样本"对分类器训练更有价值。

    Args:
        train_features: (N_train, F) 训练集特征
        val_features: (N_val, F) 验证集特征
        train_labels: (N_train,) 训练集硬标签
        train_fg_labels: (N_train,) 训练集细粒度标签 (alpha 分数)
        val_labels: (N_val,) 验证集标签
        config: 配置字典
        device: torch.device
        save_dir: 保存目录
        fold_id: 当前 fold 编号
        history_writer: CSV writer 用于记录每轮 history

    Returns:
        dict: 最佳 epoch 的训练集和验证集指标
    """
    print("\n" + "=" * 60)
    print(f"Stage 3: DNN + Meta-Learning 训练 (Fold {fold_id})")
    print("=" * 60)

    F_dim = train_features.shape[1]
    input_size = F_dim
    output_size = 2
    num_epochs = config.get('epochs', 200)
    batch_size = config.get('batch_size', 32)
    lr = config.get('mdfg_dnn_lr', 0.001)
    weight_decay = config.get('mdfg_dnn_wd', 1e-3)
    n_pairs = config.get('mdfg_n_pairs', 5)

    # 归一化
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_norm = scaler.fit_transform(train_features)
    val_norm = scaler.transform(val_features)

    # 保存 scaler (用于后续测试集评估)
    if save_dir:
        scaler_path = Path(save_dir) / f'scaler_fold{fold_id}.pkl'
        with open(str(scaler_path), 'wb') as f:
            pickle.dump(scaler, f)

    # 计算细粒度样本权重: alpha 越接近 0.5 权重越高
    fg_array = np.array(train_fg_labels, dtype=np.float32)
    # weight = 1 + |alpha - 0.5| * 2  → 边界样本(alpha=0.5)权重=1, 极端样本(alpha=0或1)权重=2
    # 实际上我们对困难样本给更高权重: weight = 1 + (1 - 2*|alpha - 0.5|)
    sample_weights = 1.0 + (1.0 - 2.0 * np.abs(fg_array - 0.5))
    sample_weights = sample_weights.astype(np.float32)
    print(f"  细粒度标签范围: [{fg_array.min():.1f}, {fg_array.max():.1f}]")
    print(f"  样本权重范围: [{sample_weights.min():.2f}, {sample_weights.max():.2f}]")

    # Shuffle 训练集 (同时 shuffle 权重)
    perm = np.random.permutation(len(train_norm))
    X_train = train_norm[perm]
    y_train = train_labels[perm]
    w_train = sample_weights[perm]

    # DataLoader
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(w_train, dtype=torch.float32)
    )
    val_dataset = TensorDataset(
        torch.tensor(val_norm, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.long)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # 构建 DNN
    model = DNN_Net(input_size, output_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(reduction='none')  # 使用 none reduction 以应用样本权重

    # 确定少数类和多数类
    minority_class, majority_class = get_minority_majority_classes(y_train)
    print(f"  少数类: {minority_class}, 多数类: {majority_class}")
    print(f"  训练集: {len(X_train)}, 验证集: {len(val_norm)}")

    # 训练循环
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_train_metrics = None
    best_val_metrics = None
    best_conf_matrix = None
    history_rows = []

    for epoch in range(num_epochs):
        model.train()
        correct = 0
        total_loss = 0.0

        for batch_data in train_loader:
            batch_inputs = batch_data[0].to(device)
            batch_targets = batch_data[1].to(device).long()
            batch_weights = batch_data[2].to(device)

            optimizer.zero_grad()
            output, pre_meta_features = model(batch_inputs)

            # 分类损失 (使用细粒度样本权重)
            cls_loss_per_sample = criterion(output, batch_targets)
            cls_loss = (cls_loss_per_sample * batch_weights).mean()

            # 元学习损失
            try:
                meta_inputs, meta_targets = construct_meta_batch(
                    pre_meta_features.detach(),
                    batch_targets.cpu().numpy(),
                    minority_class, majority_class,
                    n_pairs=n_pairs, device=device
                )
                if meta_inputs is not None:
                    pairwise_scores = model(meta_inputs, concat=True)
                    m_loss = meta_learning_loss(pairwise_scores, meta_targets, batch_inputs)
                    loss = cls_loss + m_loss
                else:
                    loss = cls_loss
            except Exception:
                loss = cls_loss

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            pred = output.argmax(dim=1)
            correct += int((pred == batch_targets).sum())
            total_loss += loss.item()

        train_acc = correct / len(train_loader.dataset)
        avg_loss = total_loss / len(train_loader)

        # 验证
        model.eval()
        all_preds = []
        all_probs = []
        all_true = []
        val_loss_total = 0.0

        with torch.no_grad():
            for v_inputs, v_targets in val_loader:
                v_inputs = v_inputs.to(device)
                v_targets = v_targets.to(device).long()
                v_output, _ = model(v_inputs)
                v_loss = criterion(v_output, v_targets)
                val_loss_total += v_loss.mean().item()

                prob = v_output.cpu().numpy()
                pred = v_output.argmax(dim=1).cpu().numpy()
                all_preds.extend(pred)
                all_probs.extend(prob[:, 1])
                all_true.extend(v_targets.cpu().numpy())

        all_true = np.array(all_true)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)

        # 训练集指标
        train_all_preds = []
        train_all_true = []
        train_all_probs = []
        with torch.no_grad():
            for t_data in DataLoader(train_dataset, batch_size=batch_size, shuffle=False):
                t_inputs = t_data[0].to(device)
                t_targets = t_data[1]
                t_output, _ = model(t_inputs)
                prob = t_output.cpu().numpy()
                pred = t_output.argmax(dim=1).cpu().numpy()
                train_all_preds.extend(pred)
                train_all_probs.extend(prob[:, 1])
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
            'val_loss': val_loss_total / len(val_loader),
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
        history_rows.append(history_row)

        if history_writer:
            history_writer.writerow(history_row)
            # 每轮 epoch 后实时 flush 到磁盘
            if history_file_handle:
                history_file_handle.flush()

        # 更新最佳
        val_bal_acc = (val_metrics['Recall'] + val_metrics['Specificity']) / 2.0
        if val_bal_acc > best_val_acc:
            best_val_acc = val_bal_acc
            best_val_f1 = val_metrics['F1']
            best_epoch = epoch + 1
            best_train_metrics = copy.deepcopy(train_metrics)
            best_val_metrics = copy.deepcopy(val_metrics)
            best_conf_matrix = confusion_matrix(all_true, all_preds, labels=[0, 1])

            # 保存最佳模型
            if save_dir:
                model_path = Path(save_dir) / f'mdfg_best_model_fold{fold_id}.pth'
                torch.save(model.state_dict(), str(model_path))

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch [{epoch + 1}/{num_epochs}] "
                  f"Train Loss={avg_loss:.4f} Acc={train_metrics['Accuracy']:.4f} F1={train_metrics['F1']:.4f} | "
                  f"Val Loss={val_loss_total / len(val_loader):.4f} "
                  f"Acc={val_metrics['Accuracy']:.4f} F1={val_metrics['F1']:.4f}")

        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()

    print(f"\n  ✅ Fold {fold_id} 最佳: Epoch {best_epoch}, "
          f"Val BalAcc={best_val_acc:.4f}, F1={best_val_f1:.4f}")

    return {
        'best_epoch': best_epoch,
        'best_train_metrics': best_train_metrics,
        'best_val_metrics': best_val_metrics,
        'best_conf_matrix': best_conf_matrix,
        'history_rows': history_rows,
    }


# ==============================================================================
# MDFG 完整流水线
# ==============================================================================

def run_mdfg_fold(train_features, train_labels, val_features, val_labels,
                  config, device, save_dir=None, fold_id=0,
                  history_writer=None, history_file_handle=None):
    """
    运行单个 fold 的 MDFG 三阶段流水线

    Args:
        train_features: (N_train, F) 训练集特征
        train_labels: (N_train,) 训练集标签
        val_features: (N_val, F) 验证集特征
        val_labels: (N_val,) 验证集标签
        config: 配置
        device: torch.device
        save_dir: 保存目录
        fold_id: fold 编号
        history_writer: history CSV writer

    Returns:
        dict: fold 结果
    """
    print(f"\n{'#' * 70}")
    print(f"# MDFG Fold {fold_id}")
    print(f"# 训练集: {len(train_labels)} (Alert: {np.sum(train_labels == 0)}, "
          f"Fatigue: {np.sum(train_labels == 1)})")
    print(f"# 验证集: {len(val_labels)} (Alert: {np.sum(val_labels == 0)}, "
          f"Fatigue: {np.sum(val_labels == 1)})")
    print(f"{'#' * 70}")

    fold_save_dir = None
    if save_dir:
        fold_save_dir = str(Path(save_dir) / f'fold_{fold_id}')
        Path(fold_save_dir).mkdir(parents=True, exist_ok=True)

    # Stage 1: 可信样本提取
    stage1_result = stage1_extract_confident_samples(
        train_features, train_labels, config, device, save_dir=fold_save_dir
    )

    # Stage 2: 细粒度标签生成
    stage2_result = stage2_gmm_fine_grained_labels(
        stage1_result, config, save_dir=fold_save_dir
    )

    # Stage 3: DNN + Meta-Learning 训练
    stage3_result = stage3_train_dnn(
        train_features, train_labels, stage2_result['train_fg_labels'],
        val_features, val_labels, config, device,
        save_dir=fold_save_dir, fold_id=fold_id,
        history_writer=history_writer,
        history_file_handle=history_file_handle
    )

    return stage3_result


def run_mdfg_experiment(features, labels, subjects, config, device, save_dir):
    """
    运行完整的 MDFG 实验 (K-fold 或 LOSO)

    Args:
        features: (N, F) 全部特征
        labels: (N,) 全部标签
        subjects: (N,) 受试者 ID
        config: 实验配置
        device: torch.device
        save_dir: 保存目录

    Returns:
        dict: 完整实验结果
    """
    validation_strategy = config.get('validation_strategy', 'k_fold')
    k_fold = config.get('k_fold', 5)
    fold_assignments = config.get('fold_assignments', None)
    test_subject_ids = config.get('test_subject_ids', None)
    val_subject_ids_per_fold = config.get('val_subject_ids_per_fold', None)

    unique_subjects = sorted(set(subjects))
    print(f"\n{'=' * 70}")
    print(f"MDFG 实验: {config.get('exp_name', 'MDFG')}")
    print(f"验证策略: {validation_strategy}")
    print(f"受试者: {unique_subjects} ({len(unique_subjects)} 个)")
    print(f"难度: {config.get('difficulty', 'easy')}")
    print(f"{'=' * 70}")

    # 确定测试集 (如果有)
    test_mask = None
    test_features, test_labels, test_subjects = None, None, None
    if test_subject_ids:
        test_mask = np.isin(subjects.astype(np.int64), np.array(test_subject_ids, dtype=np.int64))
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

    # 初始化 CSV 文件
    fold_metrics_file = str(Path(save_dir) / 'fold_metrics.csv')

    all_fold_results = {}

    for fold_info in folds:
        fold_id = fold_info['fold_id']
        val_sids = fold_info['val_subjects']
        train_sids = fold_info['train_subjects']

        # 划分数据 (确保类型一致, 避免 np.isin 在 int vs np.int64 时匹配失败)
        train_mask = np.isin(tv_subjects.astype(np.int64), np.array(train_sids, dtype=np.int64))
        val_mask = np.isin(tv_subjects.astype(np.int64), np.array(val_sids, dtype=np.int64))

        fold_train_features = tv_features[train_mask]
        fold_train_labels = tv_labels[train_mask]
        fold_val_features = tv_features[val_mask]
        fold_val_labels = tv_labels[val_mask]

        if len(fold_train_labels) == 0 or len(fold_val_labels) == 0:
            print(f"⚠️ Fold {fold_id}: 训练集或验证集为空, 跳过")
            continue

        # 每个 fold 单独的 history 文件, 每轮 epoch 实时 flush
        history_file = str(Path(save_dir) / f'history_fold{fold_id}.csv')
        _init_history_csv(history_file)

        with open(history_file, 'a', newline='') as hf:
            history_writer = csv.DictWriter(hf, fieldnames=_get_history_fieldnames())

            # 运行 MDFG 三阶段
            fold_result = run_mdfg_fold(
                fold_train_features, fold_train_labels,
                fold_val_features, fold_val_labels,
                config, device, save_dir=save_dir,
                fold_id=fold_id,
                history_writer=history_writer,
                history_file_handle=hf
            )
            all_fold_results[fold_id] = fold_result

    # 保存 fold_metrics.csv
    _save_fold_metrics(all_fold_results, fold_metrics_file, config)

    # 测试集评估 (如果有)
    if test_features is not None:
        _evaluate_test_set(all_fold_results, test_features, test_labels,
                           config, device, save_dir)

    # 打印汇总
    _print_summary(all_fold_results)

    return all_fold_results


# ==============================================================================
# Fold 构建
# ==============================================================================

def _build_folds(unique_subjects, strategy, k_fold,
                 fold_assignments=None, val_subject_ids_per_fold=None):
    """
    构建 fold 划分

    Args:
        unique_subjects: 排序后的唯一受试者 ID 列表
        strategy: 'k_fold' 或 'loso'
        k_fold: K 折数
        fold_assignments: 手动指定每个 fold 的编号和验证集受试者
            格式: [{'fold_id': 1, 'val_subjects': [1,2]}, ...]
        val_subject_ids_per_fold: 每个 fold 的验证集受试者 ID
            格式: {1: [1,2], 2: [3,4], ...}

    Returns:
        list of dict: [{'fold_id', 'val_subjects', 'train_subjects'}, ...]
    """
    from sklearn.model_selection import KFold

    folds = []

    if fold_assignments:
        # 使用手动指定的 fold 划分
        for fa in fold_assignments:
            fold_id = fa['fold_id']
            val_sids = fa['val_subjects']
            train_sids = [s for s in unique_subjects if s not in val_sids]
            folds.append({
                'fold_id': fold_id,
                'val_subjects': val_sids,
                'train_subjects': train_sids,
            })
    elif val_subject_ids_per_fold:
        # 使用指定的验证集受试者
        for fold_id, val_sids in val_subject_ids_per_fold.items():
            train_sids = [s for s in unique_subjects if s not in val_sids]
            folds.append({
                'fold_id': fold_id,
                'val_subjects': val_sids,
                'train_subjects': train_sids,
            })
    elif strategy == 'loso':
        # Leave-One-Subject-Out
        for i, subject in enumerate(unique_subjects):
            folds.append({
                'fold_id': i + 1,
                'val_subjects': [subject],
                'train_subjects': [s for s in unique_subjects if s != subject],
            })
    else:
        # K-Fold
        actual_k = min(k_fold, len(unique_subjects))
        kf = KFold(n_splits=actual_k, shuffle=True, random_state=42)
        for i, (train_idx, val_idx) in enumerate(kf.split(unique_subjects)):
            val_sids = [unique_subjects[j] for j in val_idx]
            train_sids = [unique_subjects[j] for j in train_idx]
            folds.append({
                'fold_id': i + 1,
                'val_subjects': val_sids,
                'train_subjects': train_sids,
            })

    return folds


# ==============================================================================
# 结果保存
# ==============================================================================

def _get_history_fieldnames():
    return [
        'fold', 'epoch',
        'train_loss', 'train_accuracy', 'train_precision', 'train_recall',
        'train_specificity', 'train_f1', 'train_auc', 'train_kappa',
        'train_TN', 'train_FP', 'train_FN', 'train_TP',
        'val_loss', 'val_accuracy', 'val_precision', 'val_recall',
        'val_specificity', 'val_f1', 'val_auc', 'val_kappa',
        'val_TN', 'val_FP', 'val_FN', 'val_TP',
    ]


def _init_history_csv(filepath):
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_get_history_fieldnames())
        writer.writeheader()


def _save_fold_metrics(all_fold_results, filepath, config):
    """
    保存 fold_metrics.csv

    包含每个 fold 的最佳结果:
    - 训练集指标 (Accuracy, Precision, Recall, Specificity, F1, AUC, CohenKappa, TN, FP, FN, TP)
    - 验证集指标 (同上)
    - 最后一行: mean 和 std
    """
    fieldnames = ['fold']

    # 训练集指标
    for prefix in ['train', 'val']:
        for metric in ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'AUC', 'CohenKappa']:
            fieldnames.append(f'{prefix}_{metric}')
        for cm_val in ['TN', 'FP', 'FN', 'TP']:
            fieldnames.append(f'{prefix}_{cm_val}')

    rows = []
    for fold_id, result in sorted(all_fold_results.items()):
        row = {'fold': fold_id}
        for prefix, metrics_key in [('train', 'best_train_metrics'), ('val', 'best_val_metrics')]:
            metrics = result.get(metrics_key, {})
            if metrics:
                for metric in ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'AUC', 'CohenKappa']:
                    row[f'{prefix}_{metric}'] = f"{metrics.get(metric, 0):.4f}"
                for cm_val in ['TN', 'FP', 'FN', 'TP']:
                    row[f'{prefix}_{cm_val}'] = metrics.get(cm_val, 0)
        rows.append(row)

    # 计算 mean 和 std
    if rows:
        mean_row = {'fold': 'mean'}
        std_row = {'fold': 'std'}

        for key in fieldnames[1:]:
            values = []
            for row in rows:
                try:
                    values.append(float(row[key]))
                except (ValueError, TypeError, KeyError):
                    pass
            if values:
                mean_row[key] = f"{np.mean(values):.4f}"
                std_row[key] = f"{np.std(values):.4f}"
            else:
                mean_row[key] = 'N/A'
                std_row[key] = 'N/A'

        rows.append(mean_row)
        rows.append(std_row)

    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"\n✅ Fold metrics 已保存到: {filepath}")


def _evaluate_test_set(all_fold_results, test_features, test_labels,
                       config, device, save_dir):
    """使用每个 fold 保存的最佳模型在测试集上评估"""
    print("\n" + "=" * 60)
    print("测试集评估")
    print("=" * 60)

    from sklearn.preprocessing import StandardScaler

    F_dim = test_features.shape[1]
    batch_size = config.get('batch_size', 32)
    test_results = []

    for fold_id, result in sorted(all_fold_results.items()):
        model_path = Path(save_dir) / f'fold_{fold_id}' / f'mdfg_best_model_fold{fold_id}.pth'
        if not model_path.exists():
            print(f"⚠️ Fold {fold_id} 模型不存在, 跳过")
            continue

        model = DNN_Net(F_dim, 2).to(device)
        model.load_state_dict(torch.load(str(model_path), map_location=device, weights_only=True))
        model.eval()

        # 加载训练时保存的 scaler
        scaler_path = Path(save_dir) / f'fold_{fold_id}' / f'scaler_fold{fold_id}.pkl'
        if scaler_path.exists():
            with open(str(scaler_path), 'rb') as f:
                scaler = pickle.load(f)
            test_norm = scaler.transform(test_features)
        else:
            # 兼容旧版本: 如果 scaler 不存在, 使用测试集自身归一化
            scaler = StandardScaler()
            test_norm = scaler.fit_transform(test_features)

        test_dataset = TensorDataset(
            torch.tensor(test_norm, dtype=torch.float32),
            torch.tensor(test_labels, dtype=torch.long)
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        all_preds = []
        all_probs = []
        all_true = []

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(device)
                output, _ = model(inputs)
                prob = output.cpu().numpy()
                pred = output.argmax(dim=1).cpu().numpy()
                all_preds.extend(pred)
                all_probs.extend(prob[:, 1])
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
        test_metrics_file = str(Path(save_dir) / 'test_metrics.csv')
        fieldnames = ['fold', 'Accuracy', 'Precision', 'Recall', 'Specificity',
                      'F1', 'AUC', 'CohenKappa', 'TN', 'FP', 'FN', 'TP']
        with open(test_metrics_file, 'w', newline='') as f:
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

            # Mean/Std
            mean_row = {'fold': 'mean'}
            std_row = {'fold': 'std'}
            for k in fieldnames[1:]:
                vals = [r.get(k, 0) for r in test_results]
                mean_row[k] = f"{np.mean(vals):.4f}" if k not in ['TN', 'FP', 'FN', 'TP'] else f"{np.mean(vals):.1f}"
                std_row[k] = f"{np.std(vals):.4f}" if k not in ['TN', 'FP', 'FN', 'TP'] else f"{np.std(vals):.1f}"
            writer.writerow(mean_row)
            writer.writerow(std_row)

        print(f"\n✅ 测试集指标已保存到: {test_metrics_file}")


def _print_summary(all_fold_results):
    """打印实验汇总"""
    print("\n" + "=" * 70)
    print("MDFG 实验汇总")
    print("=" * 70)

    val_accs = []
    val_f1s = []

    for fold_id, result in sorted(all_fold_results.items()):
        val_m = result.get('best_val_metrics', {})
        train_m = result.get('best_train_metrics', {})
        best_epoch = result.get('best_epoch', 0)

        if val_m:
            val_accs.append(val_m['Accuracy'])
            val_f1s.append(val_m['F1'])

        print(f"  Fold {fold_id} (Epoch {best_epoch}):")
        if train_m:
            print(f"    Train: Acc={train_m['Accuracy']:.4f}, F1={train_m['F1']:.4f}, "
                  f"AUC={train_m['AUC']:.4f}")
        if val_m:
            print(f"    Val:   Acc={val_m['Accuracy']:.4f}, F1={val_m['F1']:.4f}, "
                  f"AUC={val_m['AUC']:.4f}")
            cm = result.get('best_conf_matrix')
            if cm is not None:
                print(f"    CM:    TN={cm[0, 0]}, FP={cm[0, 1]}, FN={cm[1, 0]}, TP={cm[1, 1]}")

    if val_accs:
        print(f"\n  Mean Val Acc: {np.mean(val_accs):.4f} ± {np.std(val_accs):.4f}")
        print(f"  Mean Val F1:  {np.mean(val_f1s):.4f} ± {np.std(val_f1s):.4f}")
