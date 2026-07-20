"""
MIGCN 视频预处理：提取面部区域特征 (ResNet-18)

适用于 MIGCN (Prior Knowledge-Guided Multi-Information Graph Convolutional Network)
参考: 2025-ESWA-Prior knowledge-guided multi-information graph convolutional network for driver drowsiness detection

预处理流程:
    视频 → MediaPipe FaceMesh 人脸关键点
         → 6 个面部区域裁剪 (left eye, right eye, nose, left mouth, right mouth, global face)
         → ResNet-18 特征提取 (投影到 D 维)
         → 滑动窗口分组 (non-overlapping snippets)
         → 保存为 .npy

输出:
    migcn_{difficulty}_features.npy   (N, K*D)  多源特征 (K=6 区域, D=投影维度)
    migcn_{difficulty}_labels.npy     (N,)      二分类标签 (0=alert, 1=sleepy)
    migcn_{difficulty}_subjects.npy   (N,)      被试编号

数据目录结构:
    Data_original/
    ├── 01/
    │   ├── alert/easy/training_video.mp4
    │   ├── alert/hard/training_video.mp4
    │   ├── sleepy/easy/training_video.mp4
    │   └── sleepy/hard/training_video.mp4
    ├── 02/
    └── ...

用法:
    python preprocessing/preprocess_video_migcn.py \
        --data_dir /path/to/Data_original \
        --output_dir /path/to/preprocessed_features \
        --difficulty easy \
        --fps 30 \
        --window_size 1.0

nohup python preprocessing/preprocess_video_migcn.py --output_dir /data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_migcn_hard --difficulty hard > result_migcn_preprocess_hard.out &
"""

import os
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm


# ==============================================================================
# MediaPipe FaceMesh 面部区域关键点索引
# ==============================================================================

# 5 个先验知识区域 + 1 个全局区域
# 参考: MediaPipe FaceMesh 468 点模型
REGION_LANDMARK_INDICES = {
    'left_eye': [362, 385, 386, 387, 388, 466, 263, 373, 374, 380],
    'right_eye': [33, 160, 159, 158, 157, 173, 133, 153, 145, 144],
    'nose': [1, 2, 98, 327, 168, 6, 197, 195, 5, 4],
    'left_mouth': [291, 308, 415, 310, 311, 312, 286],
    'right_mouth': [61, 185, 191, 80, 81, 82, 84],
}

# 全局面部轮廓 (用于全局人脸裁剪)
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]

# 区域顺序 (K=6): left_eye, right_eye, nose, left_mouth, right_mouth, global
REGION_NAMES = ['left_eye', 'right_eye', 'nose', 'left_mouth', 'right_mouth', 'global']


# ==============================================================================
# ResNet-18 特征提取器
# ==============================================================================

class ResNet18FeatureExtractor(nn.Module):
    """
    基于 ResNet-18 的多源特征提取器 (MSFE backbone)

    论文 Section 3.2: 使用 ResNet-18 从 6 个面部区域提取特征
    - 5 个先验知识区域 (le, re, no, lm, rm): 基于面部关键点定位裁剪
    - 1 个全局区域 (gl): 整张人脸, 提供全局信息

    输出特征维度: D (通过投影层从 512 维降至 D 维, 论文 D=64)

    Args:
        feature_dim: 投影后的特征维度 (默认 64, 与论文一致)
        pretrained: 是否使用 ImageNet 预训练权重
    """

    def __init__(self, feature_dim=64, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        # 移除最终分类层, 保留到 avgpool (输出 512 维)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        # 投影层: 512 → D
        self.projection = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )

        self.feature_dim = feature_dim

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 面部区域裁剪图像, 已归一化

        Returns:
            features: (B, D) 特征向量
        """
        feat = self.backbone(x)             # (B, 512, 1, 1)
        feat = feat.view(feat.size(0), -1)  # (B, 512)
        feat = self.projection(feat)        # (B, D)
        return feat


# ==============================================================================
# 人脸区域裁剪
# ==============================================================================

def _get_landmark_point(landmarks_3d, idx, h, w):
    """获取单个关键点像素坐标"""
    lm = landmarks_3d[idx]
    return (lm.x * w, lm.y * h)


def _compute_center(landmarks_3d, indices, h, w):
    """计算关键点组的中心点 (论文 Eq.3)"""
    points = [_get_landmark_point(landmarks_3d, i, h, w) for i in indices]
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return cx, cy


def _dist(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _crop_region(image, landmarks_3d, region_name, crop_size=112):
    """
    裁剪单个面部区域

    论文 Section 3.2: 基于面部关键点计算中心点 (Eq.3), 裁剪并 resize 到 112×112

    Args:
        image: BGR 图像 (H, W, 3)
        landmarks_3d: MediaPipe 关键点对象
        region_name: 区域名称
        crop_size: 裁剪目标尺寸

    Returns:
        crop: (crop_size, crop_size, 3) BGR 图像
    """
    h, w = image.shape[:2]

    if region_name == 'global':
        # 全局人脸: 使用 face oval 的包围盒 + padding
        face_points = [_get_landmark_point(landmarks_3d, i, h, w) for i in FACE_OVAL_INDICES]
        xs = [p[0] for p in face_points]
        ys = [p[1] for p in face_points]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        region_size = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.15
    else:
        indices = REGION_LANDMARK_INDICES[region_name]
        cx, cy = _compute_center(landmarks_3d, indices, h, w)
        # 根据关键点分布估算裁剪大小
        points = [_get_landmark_point(landmarks_3d, i, h, w) for i in indices]
        if len(points) >= 2:
            max_d = max(_dist(points[0], p) for p in points[1:])
            region_size = max(max_d * 2.5, crop_size * 0.4)
        else:
            region_size = crop_size * 0.5

    half = int(region_size / 2)
    x1 = max(0, int(cx) - half)
    y1 = max(0, int(cy) - half)
    x2 = min(w, int(cx) + half)
    y2 = min(h, int(cy) + half)

    # 确保裁剪区域非空
    if x2 <= x1 or y2 <= y1:
        return np.zeros((crop_size, crop_size, 3), dtype=np.uint8)

    crop = image[y1:y2, x1:x2]
    crop = cv2.resize(crop, (crop_size, crop_size))
    return crop


# ==============================================================================
# 视频处理
# ==============================================================================

def process_video_to_regions(video_path, target_fps=30, crop_size=112, detector='mediapipe'):
    """
    从视频中提取逐帧多源区域裁剪

    论文 Section 4.1.4: 使用 Dlib/OpenCV 人脸对齐 + Face++ 关键点检测,
    帧 resize 到 112×112×3.

    Args:
        video_path: 视频文件路径
        target_fps: 目标帧率
        crop_size: 裁剪图像尺寸 (默认 112, 与论文一致)
        detector: 人脸检测器 (mediapipe / dlib)

    Returns:
        all_frame_regions: list of np.ndarray, 每帧 (K, crop_size, crop_size, 3) BGR
    """
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_skip = max(1, int(round(original_fps / target_fps)))

    all_frame_regions = []
    prev_regions = None
    frame_idx = 0

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                regions = []
                for rname in REGION_NAMES:
                    crop = _crop_region(frame, landmarks.landmark, rname, crop_size)
                    regions.append(crop)
                regions = np.array(regions)  # (K, crop_size, crop_size, 3)
                all_frame_regions.append(regions)
                prev_regions = regions
            else:
                # 未检测到人脸: 用前帧填充
                if prev_regions is not None:
                    all_frame_regions.append(prev_regions)
                else:
                    blank = np.zeros((len(REGION_NAMES), crop_size, crop_size, 3), dtype=np.uint8)
                    all_frame_regions.append(blank)

            frame_idx += 1

    cap.release()
    return all_frame_regions


def extract_features_from_regions(frame_regions_list, extractor, device, batch_size=64):
    """
    使用 ResNet-18 从帧区域列表中提取特征

    论文 Section 4.1.2: K=6, D=64, ResNet-18 作为 MSFE

    Args:
        frame_regions_list: list of (K, H, W, 3) BGR arrays
        extractor: ResNet18FeatureExtractor 实例
        device: torch.device
        batch_size: 批处理大小

    Returns:
        features: (L, K*D) 多源特征矩阵 (论文 Eq.4 的 M)
    """
    extractor.eval()
    all_features = []

    # ImageNet 归一化参数
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    with torch.no_grad():
        batch = []
        for frame_regions in frame_regions_list:
            for k in range(frame_regions.shape[0]):
                img = frame_regions[k]
                # BGR → RGB, uint8 → float32, 归一化
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                img = (img - mean) / std
                img = img.transpose(2, 0, 1)  # (3, H, W)
                batch.append(img)

            if len(batch) >= batch_size * len(REGION_NAMES):
                tensor = torch.tensor(np.array(batch), dtype=torch.float32).to(device)
                feats = extractor(tensor)  # (B', D)
                all_features.append(feats.cpu().numpy())
                batch = []

        # 剩余批次
        if batch:
            tensor = torch.tensor(np.array(batch), dtype=torch.float32).to(device)
            feats = extractor(tensor)
            all_features.append(feats.cpu().numpy())

    if not all_features:
        return np.array([])

    all_feats = np.concatenate(all_features, axis=0)  # (L*K, D)
    K = len(REGION_NAMES)
    D = all_feats.shape[1]

    n_frames = len(frame_regions_list)
    expected = n_frames * K
    if all_feats.shape[0] < expected:
        # 填充不足的部分
        pad = np.zeros((expected - all_feats.shape[0], D), dtype=np.float32)
        all_feats = np.concatenate([all_feats, pad], axis=0)

    features = all_feats[:expected].reshape(n_frames, K * D)  # (L, K*D)
    return features.astype(np.float32)


def group_into_snippets(features, fps, window_size=1.0):
    """
    将逐帧特征分组为 non-overlapping snippets

    论文 Section 4.1.4: "The size and step of the sliding window are set to match
    the frame rate of each dataset. Consequently, the obtained n snippets are non-overlapping."

    Args:
        features: (L, K*D) 逐帧特征
        fps: 帧率 (= snippet 帧数)
        window_size: 窗口大小 (秒), 默认 1.0

    Returns:
        snippets: list of (W, K*D) snippets, W = int(window_size * fps)
    """
    window_frames = int(window_size * fps)
    if window_frames <= 0:
        window_frames = 1

    n_frames = features.shape[0]
    snippets = []

    start = 0
    while start + window_frames <= n_frames:
        snippets.append(features[start:start + window_frames])
        start += window_frames  # non-overlapping

    # 处理剩余帧: 不足一个窗口的尾部帧
    if start < n_frames and (n_frames - start) >= window_frames // 2:
        # 填充到完整窗口
        remaining = features[start:]
        pad = np.tile(remaining[-1:], (window_frames - remaining.shape[0], 1))
        snippets.append(np.concatenate([remaining, pad], axis=0))

    return snippets


# ==============================================================================
# 完整预处理流水线
# ==============================================================================

def preprocess_video_migcn(video_path, fps=30, window_size=1.0, crop_size=112,
                            feature_dim=64, detector='mediapipe', device='cpu'):
    """
    完整的视频→MIGCN多源特征流水线

    Args:
        video_path: 视频文件路径
        fps: 目标帧率 (论文: DROZY=30fps, UTA-RLDD=15fps)
        window_size: snippet 窗口大小 (秒)
        crop_size: 面部区域裁剪尺寸 (默认 112)
        feature_dim: ResNet-18 投影维度 (默认 64, 论文 D=64)
        detector: 人脸检测器
        device: 计算设备

    Returns:
        snippets: list of (W, K*D) 特征 snippets
        n_snippets: snippet 数量
    """
    # Step 1: 提取逐帧区域裁剪
    frame_regions = process_video_to_regions(video_path, target_fps=fps,
                                              crop_size=crop_size, detector=detector)

    if not frame_regions:
        return [], 0

    # Step 2: ResNet-18 特征提取
    extractor = ResNet18FeatureExtractor(feature_dim=feature_dim, pretrained=True).to(device)
    features = extract_features_from_regions(frame_regions, extractor, device)

    # Step 3: 分组为 snippets
    snippets = group_into_snippets(features, fps, window_size)

    return snippets, len(snippets)


def preprocess_dataset_migcn(data_dir, output_dir, difficulty='easy', fps=30,
                              window_size=1.0, crop_size=112, feature_dim=64,
                              detector='mediapipe', device='cuda:0'):
    """
    批量预处理整个数据集

    Args:
        data_dir: Data_original 根目录
        output_dir: 特征保存目录
        difficulty: 难度 'easy' 或 'hard'
        fps: 目标帧率
        window_size: snippet 窗口大小 (秒)
        crop_size: 面部区域裁剪尺寸
        feature_dim: 特征维度
        detector: 人脸检测器
        device: 计算设备
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = sorted([d.name for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()])
    print(f"发现 {len(subjects)} 个受试者: {subjects}")

    states = ['alert', 'sleepy']
    K = len(REGION_NAMES)
    D = feature_dim

    all_features = []  # (N, K*D)
    all_labels = []    # (N,)
    all_subjects = []  # (N,)

    for subject in tqdm(subjects, desc="处理受试者"):
        for state in states:
            video_path = data_dir / subject / state / difficulty / 'training_video.mp4'
            if not video_path.exists():
                print(f"  ⚠️ 跳过: {video_path} 不存在")
                continue

            try:
                snippets, n_snip = preprocess_video_migcn(
                    video_path, fps=fps, window_size=window_size,
                    crop_size=crop_size, feature_dim=feature_dim,
                    detector=detector, device=device,
                )

                if n_snip == 0:
                    print(f"  ⚠️ 跳过: {video_path} 无有效片段")
                    continue

                label = 0 if state == 'alert' else 1

                # 每个 snippet 取平均帧特征作为该 snippet 的表征
                # (论文中 L 帧共同构成一个样本, 这里取平均简化)
                for snip in snippets:
                    # 对 snippet 内的帧取平均, 得到 (K*D,) 向量
                    snip_mean = snip.mean(axis=0)  # (K*D,)
                    all_features.append(snip_mean)
                    all_labels.append(label)
                    all_subjects.append(int(subject))

                print(f"  受试者 {subject}, {state}, {difficulty}: {n_snip} snippets")

            except Exception as e:
                print(f"  ❌ 处理失败 {video_path}: {e}")
                import traceback
                traceback.print_exc()
                continue

    if not all_features:
        raise RuntimeError("未成功处理任何视频")

    all_features = np.array(all_features, dtype=np.float32)  # (N, K*D)
    all_labels = np.array(all_labels, dtype=np.int64)        # (N,)
    all_subjects = np.array(all_subjects, dtype=np.int64)    # (N,)

    print(f"\n总计: {len(all_labels)} snippets")
    print(f"  Alert: {np.sum(all_labels == 0)}, Sleepy: {np.sum(all_labels == 1)}")
    print(f"  特征形状: {all_features.shape} (K={K}, D={D}, K*D={K * D})")

    # 保存
    save_prefix = output_dir / f"migcn_{difficulty}"
    np.save(f"{save_prefix}_features.npy", all_features)
    np.save(f"{save_prefix}_labels.npy", all_labels)
    np.save(f"{save_prefix}_subjects.npy", all_subjects)

    # 保存元数据
    import json
    metadata = {
        'method': 'MIGCN',
        'difficulty': difficulty,
        'fps': fps,
        'window_size': window_size,
        'crop_size': crop_size,
        'feature_dim': feature_dim,
        'num_regions': K,
        'region_names': REGION_NAMES,
        'detector': detector,
        'n_subjects': len(subjects),
        'subject_ids': subjects,
        'feature_shape': list(all_features.shape),
        'total_snippets': len(all_labels),
    }
    with open(f"{save_prefix}_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✅ 特征已保存到: {save_prefix}_*.npy")
    return all_features, all_labels, all_subjects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MIGCN 视频预处理: 面部区域 → ResNet-18 多源特征")
    parser.add_argument('--data_dir', type=str, default="/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original",
                        help='Data_original 根目录')
    parser.add_argument('--output_dir', type=str, default="/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_migcn_easy",
                        help='特征保存目录')
    parser.add_argument('--difficulty', type=str, default='easy', choices=['easy', 'hard'],
                        help='任务难度')
    parser.add_argument('--fps', type=int, default=30,
                        help='目标帧率')
    parser.add_argument('--window_size', type=float, default=1.0,
                        help='滑动窗口大小 (秒)')
    parser.add_argument('--crop_size', type=int, default=112,
                        help='面部区域裁剪尺寸 (默认 112)')
    parser.add_argument('--feature_dim', type=int, default=64,
                        help='ResNet-18 投影特征维度 (默认 64)')
    parser.add_argument('--detector', type=str, default='mediapipe', choices=['mediapipe', 'dlib'],
                        help='人脸检测器')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='计算设备 (ResNet-18 推理用)')

    args = parser.parse_args()
    preprocess_dataset_migcn(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        difficulty=args.difficulty,
        fps=args.fps,
        window_size=args.window_size,
        crop_size=args.crop_size,
        feature_dim=args.feature_dim,
        detector=args.detector,
        device=args.device,
    )
