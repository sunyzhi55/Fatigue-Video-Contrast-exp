"""
MDFG 特征 MMD (Maximum Mean Discrepancy) 分析

对每个受试者的每种状态 (easy+alert, easy+fatigue, hard+alert, hard+fatigue),
计算该受试者当前状态特征与群体 alert 基线之间的 MMD²。

- 基线: 同一 difficulty 下所有受试者 alert 状态的特征 (leave-one-subject-out)
- 任务对应: easy 状态对比 easy alert 基线, hard 状态对比 hard alert 基线
- 最后一行: 每个状态的跨受试者平均 MMD

用法:
    python analysis_mdfg_mmd.py \
        --easy_features /path/to/mdfg_easy_features.npy \
        --easy_labels   /path/to/mdfg_easy_labels.npy \
        --easy_subjects /path/to/mdfg_easy_subjects.npy \
        --hard_features /path/to/mdfg_hard_features.npy \
        --hard_labels   /path/to/mdfg_hard_labels.npy \
        --hard_subjects /path/to/mdfg_hard_subjects.npy \
        --output mdfg_mmd_analysis.csv

    或者用 feature_dir 自动推断:
    python analysis_mdfg_mmd.py \
        --feature_dir /path/to/preprocessed_mdfg_dir \
        --output mdfg_mmd_analysis.csv

输出 CSV 格式:
    Subject, easy_alert, easy_fatigue, hard_alert, hard_fatigue
    1,       0.0012,     0.0345,     0.0021,     0.0412
    2,       0.0009,     0.0298,     0.0018,     0.0387
    ...
    Average, 0.0011,     0.0321,     0.0019,     0.0399
"""

import argparse
import numpy as np
import csv
from pathlib import Path


# ==============================================================================
# MMD 计算
# ==============================================================================

def gaussian_kernel(X, Y, sigma):
    """
    计算高斯 RBF 核矩阵 K(X, Y)

    K(x, y) = exp(-||x - y||² / (2σ²))

    Args:
        X: (n, d) 样本矩阵
        Y: (m, d) 样本矩阵
        sigma: 核带宽参数

    Returns:
        K: (n, m) 核矩阵
    """
    # 计算成对欧氏距离的平方
    X_sq = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Y_sq = np.sum(Y ** 2, axis=1).reshape(1, -1)
    dist_sq = X_sq + Y_sq - 2 * X @ Y.T
    dist_sq = np.maximum(dist_sq, 0)  # 数值稳定性
    return np.exp(-dist_sq / (2 * sigma ** 2))


def compute_mmd_squared(X, Y, sigmas=None):
    """
    计算 MMD² (Maximum Mean Discrepancy squared) 的无偏估计

    使用多带宽高斯核 (multi-scale RBF kernel), 自动选择 bandwidth。

    MMD²(X, Y) = E[k(x,x')] + E[k(y,y')] - 2*E[k(x,y)]

    Args:
        X: (n, d) 第一组样本特征
        Y: (m, d) 第二组样本特征 (基线)
        sigmas: 核带宽列表, None 则自动选择

    Returns:
        mmd2: MMD² 值 (标量)
    """
    if len(X) < 2 or len(Y) < 2:
        return np.nan

    n, d = X.shape
    m = Y.shape[0]

    # 自动选择 bandwidth: 使用 median heuristic
    if sigmas is None:
        # 合并 X, Y 计算中位距离
        Z = np.vstack([X, Y])
        Z_sq = np.sum(Z ** 2, axis=1).reshape(-1, 1)
        dist_sq = Z_sq + Z_sq.T - 2 * Z @ Z.T
        dist_sq = np.maximum(dist_sq, 0)
        # 取上三角非零元素的中位数
        triu_idx = np.triu_indices(len(Z), k=1)
        median_dist = np.median(np.sqrt(dist_sq[triu_idx]))
        if median_dist < 1e-10:
            median_dist = 1.0
        # 多尺度 bandwidth
        sigmas = [median_dist * scale for scale in [0.25, 0.5, 1.0, 2.0, 4.0]]

    mmd2_total = 0.0

    for sigma in sigmas:
        K_xx = gaussian_kernel(X, X, sigma)
        K_yy = gaussian_kernel(Y, Y, sigma)
        K_xy = gaussian_kernel(X, Y, sigma)

        # 无偏估计: 去掉对角线
        np.fill_diagonal(K_xx, 0)
        np.fill_diagonal(K_yy, 0)

        # E[k(x,x')] = sum of off-diagonal / (n*(n-1))
        term_xx = K_xx.sum() / (n * (n - 1))
        term_yy = K_yy.sum() / (m * (m - 1))
        term_xy = K_xy.sum() / (n * m)

        mmd2_total += term_xx + term_yy - 2 * term_xy

    # 取多尺度平均
    mmd2_total /= len(sigmas)
    return mmd2_total


# ==============================================================================
# 数据加载
# ==============================================================================

def load_mdfg_data(feature_dir=None, difficulty=None,
                   features_path=None, labels_path=None, subjects_path=None):
    """
    加载 MDFG 预处理数据

    Args:
        feature_dir: 特征目录 (自动推断文件名)
        difficulty: 'easy' 或 'hard' (与 feature_dir 配合使用)
        features_path: 特征文件完整路径 (优先级高于 feature_dir)
        labels_path: 标签文件完整路径
        subjects_path: 受试者文件完整路径

    Returns:
        features: (N, F) 特征矩阵
        labels: (N,) 标签 (0=alert, 1=sleepy)
        subjects: (N,) 受试者 ID
    """
    if features_path is None:
        if feature_dir is None or difficulty is None:
            raise ValueError("需要指定 feature_dir+difficulty 或 features_path")
        prefix = Path(feature_dir) / f"mdfg_{difficulty}"
        features_path = f"{prefix}_features.npy"
        labels_path = f"{prefix}_labels.npy"
        subjects_path = f"{prefix}_subjects.npy"

    features = np.load(features_path)
    labels = np.load(labels_path)
    subjects = np.load(subjects_path)

    return features, labels, subjects


# ==============================================================================
# MMD 分析主流程
# ==============================================================================

def run_mmd_analysis(easy_data, hard_data, output_path):
    """
    运行 MMD 分析: 对每个受试者的每种状态, 计算与群体 alert 基线的 MMD

    Args:
        easy_data: (features, labels, subjects) for easy difficulty
        hard_data: (features, labels, subjects) for hard difficulty
        output_path: 输出 CSV 路径
    """
    easy_features, easy_labels, easy_subjects = easy_data
    hard_features, hard_labels, hard_subjects = hard_data

    # 获取所有受试者 (取 easy 和 hard 的并集, 排序)
    all_subjects_easy = sorted(set(easy_subjects))
    all_subjects_hard = sorted(set(hard_subjects))
    all_subjects = sorted(set(all_subjects_easy) | set(all_subjects_hard))

    print(f"受试者总数: {len(all_subjects)}")
    print(f"  Easy 数据: {len(all_subjects_easy)} 人, "
          f"Alert={np.sum(easy_labels == 0)}, Fatigue={np.sum(easy_labels == 1)}")
    print(f"  Hard 数据: {len(all_subjects_hard)} 人, "
          f"Alert={np.sum(hard_labels == 0)}, Fatigue={np.sum(hard_labels == 1)}")

    # ── 构建群体 alert 基线 (leave-one-subject-out) ──
    # 对每个 difficulty, 用所有受试者的 alert 数据构建基线
    # 计算某人的 MMD 时, 从其基线中排除该人自身 (LOSO)

    # 提取 alert 数据
    easy_alert_mask = (easy_labels == 0)
    hard_alert_mask = (hard_labels == 0)
    easy_alert_features = easy_features[easy_alert_mask]
    easy_alert_subjects = easy_subjects[easy_alert_mask]
    hard_alert_features = hard_features[hard_alert_mask]
    hard_alert_subjects = hard_subjects[hard_alert_mask]

    print(f"\n群体 alert 基线:")
    print(f"  Easy alert 样本: {len(easy_alert_features)} "
          f"(来自 {len(set(easy_alert_subjects))} 人)")
    print(f"  Hard alert 样本: {len(hard_alert_features)} "
          f"(来自 {len(set(hard_alert_subjects))} 人)")

    # ── 逐受试者、逐状态计算 MMD ──
    results = []
    state_names = ['easy_alert', 'easy_fatigue', 'hard_alert', 'hard_fatigue']

    for sid in all_subjects:
        row = {'subject': int(sid)}

        # ── Easy + Alert ──
        mask = (easy_subjects == sid) & (easy_labels == 0)
        X = easy_features[mask]
        # LOSO 基线: 排除当前受试者
        baseline_mask = (easy_alert_subjects != sid)
        Y = easy_alert_features[baseline_mask]
        row['easy_alert'] = compute_mmd_squared(X, Y) if len(X) >= 2 else np.nan

        # ── Easy + Fatigue ──
        mask = (easy_subjects == sid) & (easy_labels == 1)
        X = easy_features[mask]
        Y = easy_alert_features[baseline_mask]  # 基线不变
        row['easy_fatigue'] = compute_mmd_squared(X, Y) if len(X) >= 2 else np.nan

        # ── Hard + Alert ──
        mask = (hard_subjects == sid) & (hard_labels == 0)
        X = hard_features[mask]
        baseline_mask_h = (hard_alert_subjects != sid)
        Y = hard_alert_features[baseline_mask_h]
        row['hard_alert'] = compute_mmd_squared(X, Y) if len(X) >= 2 else np.nan

        # ── Hard + Fatigue ──
        mask = (hard_subjects == sid) & (hard_labels == 1)
        X = hard_features[mask]
        Y = hard_alert_features[baseline_mask_h]  # 基线不变
        row['hard_fatigue'] = compute_mmd_squared(X, Y) if len(X) >= 2 else np.nan

        results.append(row)

        # 打印进度
        vals = [f"{row[s]:.6f}" if not np.isnan(row[s]) else "  N/A  " for s in state_names]
        print(f"  Subject {int(sid):3d}: "
              f"eA={vals[0]}  eF={vals[1]}  hA={vals[2]}  hF={vals[3]}")

    # ── 计算平均值 (最后一行) ──
    avg_row = {'subject': 'Average'}
    for state in state_names:
        valid_values = [r[state] for r in results if not np.isnan(r[state])]
        avg_row[state] = np.mean(valid_values) if valid_values else np.nan

    # ── 写入 CSV ──
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ['Subject'] + state_names
        writer.writerow(header)

        for row in results:
            line = [row['subject']]
            for state in state_names:
                v = row[state]
                line.append(f"{v:.6f}" if not np.isnan(v) else "N/A")
            writer.writerow(line)

        # Average 行
        line = [avg_row['subject']]
        for state in state_names:
            v = avg_row[state]
            line.append(f"{v:.6f}" if not np.isnan(v) else "N/A")
        writer.writerow(line)

    print(f"\n{'=' * 60}")
    print(f"各状态平均 MMD²:")
    for state in state_names:
        v = avg_row[state]
        print(f"  {state:15s}: {v:.6f}")
    print(f"\n✅ 结果已保存到: {output_path}")

    return results, avg_row


# ==============================================================================
# 入口
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MDFG 特征 MMD 分析: 计算每人每状态与群体 alert 基线的 MMD²"
    )

    # 方式 1: 指定 feature_dir, 自动推断文件名
    parser.add_argument('--feature_dir', type=str, default=None,
                        help='特征目录 (包含 mdfg_easy_*.npy 和 mdfg_hard_*.npy)')

    # 方式 2: 分别指定每个文件路径
    parser.add_argument('--easy_features', type=str, default=None)
    parser.add_argument('--easy_labels', type=str, default=None)
    parser.add_argument('--easy_subjects', type=str, default=None)
    parser.add_argument('--hard_features', type=str, default=None)
    parser.add_argument('--hard_labels', type=str, default=None)
    parser.add_argument('--hard_subjects', type=str, default=None)

    # 输出
    parser.add_argument('--output', type=str, default='mdfg_mmd_analysis.csv',
                        help='输出 CSV 文件路径')

    args = parser.parse_args()

    print("=" * 60)
    print("MDFG 特征 MMD 分析")
    print("=" * 60)

    # 加载 Easy 数据
    print("\n加载 Easy 数据...")
    if args.easy_features:
        easy_data = load_mdfg_data(
            features_path=args.easy_features,
            labels_path=args.easy_labels,
            subjects_path=args.easy_subjects,
        )
    elif args.feature_dir:
        easy_data = load_mdfg_data(feature_dir=args.feature_dir, difficulty='easy')
    else:
        raise ValueError("请指定 --feature_dir 或 --easy_features 等参数")
    print(f"  特征: {easy_data[0].shape}, 标签: {easy_data[1].shape}")

    # 加载 Hard 数据
    print("加载 Hard 数据...")
    if args.hard_features:
        hard_data = load_mdfg_data(
            features_path=args.hard_features,
            labels_path=args.hard_labels,
            subjects_path=args.hard_subjects,
        )
    elif args.feature_dir:
        hard_data = load_mdfg_data(feature_dir=args.feature_dir, difficulty='hard')
    else:
        raise ValueError("请指定 --feature_dir 或 --hard_features 等参数")
    print(f"  特征: {hard_data[0].shape}, 标签: {hard_data[1].shape}")

    # 运行分析
    run_mmd_analysis(easy_data, hard_data, args.output)


if __name__ == '__main__':
    main()
