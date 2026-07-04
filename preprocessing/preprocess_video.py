"""
视频预处理脚本：将视频转换为 EAR (Eye Aspect Ratio) 特征 → 小波特征
适用于 MDFG (Multi-Dimensional Fine-Grained Modeling for Fatigue Detection)

数据目录结构:
    Data_original/
    ├── 01/
    │   ├── alert/
    │   │   ├── easy/training_video.mp4
    │   │   └── hard/training_video.mp4
    │   ├── sleepy/
    │   │   ├── easy/training_video.mp4
    │   │   └── hard/training_video.mp4
    │   └── ...
    ├── 02/
    └── ...

用法:
    python preprocessing/preprocess_video.py \
        --data_dir /path/to/Data_original \
        --output_dir /path/to/preprocessed_features \
        --difficulty easy \
        --fps 30 \
        --window_size 1.0 \
        --step_size 0.5
"""

import os
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm


def extract_ear_mediapipe(video_path, target_fps=None):
    """
    使用 MediaPipe FaceMesh 从视频中提取 EAR 序列

    Args:
        video_path: 视频文件路径
        target_fps: 目标帧率 (None 表示使用原始帧率)

    Returns:
        ear_sequence: (T,) EAR 值数组
        fps: 实际使用的帧率
    """
    import mediapipe as mp

    mp_face_mesh = mp.solutions.face_mesh

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = target_fps if target_fps else original_fps

    # 计算帧采样间隔
    frame_skip = max(1, int(round(original_fps / fps)))

    ear_list = []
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

            # BGR → RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                h, w = frame.shape[:2]

                # MediaPipe FaceMesh 眼睛关键点索引
                # 右眼: 33(外), 160(上1), 159(上2), 158(上3), 133(内), 145(下1), 144(下2), 153(下3)
                # 左眼: 362(外), 387(上1), 386(上2), 385(上3), 263(内), 374(下1), 373(下2), 380(下3)

                def get_point(idx):
                    lm = landmarks.landmark[idx]
                    return (lm.x * w, lm.y * h)

                # 右眼关键点
                right_eye_pts = [get_point(i) for i in [33, 160, 159, 158, 133, 145, 144, 153]]
                # 左眼关键点
                left_eye_pts = [get_point(i) for i in [362, 387, 386, 385, 263, 374, 373, 380]]

                right_ear = _compute_ear(right_eye_pts)
                left_ear = _compute_ear(left_eye_pts)
                ear = (right_ear + left_ear) / 2.0
                ear_list.append(ear)
            else:
                # 未检测到人脸，用前一个值填充或跳过
                if ear_list:
                    ear_list.append(ear_list[-1])
                else:
                    ear_list.append(0.0)

            frame_idx += 1

    cap.release()
    return np.array(ear_list, dtype=np.float32), fps


def extract_ear_dlib(video_path, target_fps=None):
    """
    使用 dlib 面部68点检测从视频中提取 EAR 序列 (备选方案)

    Args:
        video_path: 视频文件路径
        target_fps: 目标帧率

    Returns:
        ear_sequence: (T,) EAR 值数组
        fps: 实际使用的帧率
    """
    import dlib

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(
        os.environ.get("DLIB_SHAPE_PREDICTOR_PATH", "shape_predictor_68_face_landmarks.dat")
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = target_fps if target_fps else original_fps
    frame_skip = max(1, int(round(original_fps / fps)))

    ear_list = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_skip != 0:
            frame_idx += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        if len(faces) > 0:
            shape = predictor(gray, faces[0])

            # dlib 68 点: 右眼 36-41, 左眼 42-47
            right_eye = np.array([(shape.part(i).x, shape.part(i).y) for i in range(36, 42)])
            left_eye = np.array([(shape.part(i).x, shape.part(i).y) for i in range(42, 48)])

            right_ear = _compute_ear(right_eye.tolist())
            left_ear = _compute_ear(left_eye.tolist())
            ear = (right_ear + left_ear) / 2.0
            ear_list.append(ear)
        else:
            if ear_list:
                ear_list.append(ear_list[-1])
            else:
                ear_list.append(0.0)

        frame_idx += 1

    cap.release()
    return np.array(ear_list, dtype=np.float32), fps


def _compute_ear(eye_pts):
    """
    计算 Eye Aspect Ratio (EAR)

    Args:
        eye_pts: 6 个关键点 [(x,y), ...] 顺序: p1(外), p2(上1), p3(上2), p4(内), p5(下1), p6(下2)
                 或 8 个关键点 (MediaPipe 格式)

    Returns:
        EAR 值
    """
    if len(eye_pts) == 6:
        # 标准 6 点 EAR (dlib 格式)
        p1, p2, p3, p4, p5, p6 = eye_pts
    elif len(eye_pts) == 8:
        # MediaPipe 8 点 → 取 6 个关键点
        # p1=外角, p2=上(取中间), p3=上(取中间), p4=内角, p5=下(取中间), p6=下(取中间)
        p1 = eye_pts[0]
        p2 = eye_pts[1]  # 上方点
        p3 = eye_pts[3]  # 上方点(另一个)
        p4 = eye_pts[4]
        p5 = eye_pts[5]  # 下方点
        p6 = eye_pts[7]  # 下方点(另一个)
    else:
        return 0.0

    # 垂直距离
    d_v1 = np.sqrt((p2[0] - p5[0]) ** 2 + (p2[1] - p5[1]) ** 2)
    d_v2 = np.sqrt((p3[0] - p6[0]) ** 2 + (p3[1] - p6[1]) ** 2)
    # 水平距离
    d_h = np.sqrt((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2)

    if d_h == 0:
        return 0.0
    ear = (d_v1 + d_v2) / (2.0 * d_h)
    return ear


def sliding_window_segment(ear_sequence, fps, window_size=1.0, step_size=0.5):
    """
    使用滑动窗口将 EAR 序列分割成段

    Args:
        ear_sequence: (T,) EAR 值数组
        fps: 帧率
        window_size: 窗口大小 (秒)
        step_size: 步长 (秒)

    Returns:
        segments: (N, W) 每段 W 个 EAR 值
    """
    window_frames = int(window_size * fps)
    step_frames = int(step_size * fps)

    if len(ear_sequence) < window_frames:
        # 序列太短，填充
        padded = np.pad(ear_sequence, (0, window_frames - len(ear_sequence)), mode='edge')
        return padded.reshape(1, -1)

    segments = []
    start = 0
    while start + window_frames <= len(ear_sequence):
        segment = ear_sequence[start:start + window_frames]
        segments.append(segment)
        start += step_frames

    if not segments:
        # 兜底: 至少取一个窗口
        segments.append(ear_sequence[:window_frames])

    return np.array(segments, dtype=np.float32)


def extract_wavelet_features(segments, wavelet='db4', max_level=3):
    """
    对小波包分解提取能量特征

    参考 MDFG 论文: 使用 db4 小波, 最大分解层数 3, 第 3 层能量作为疲劳特征

    Args:
        segments: (N, W) 每段 EAR 信号
        wavelet: 小波基函数
        max_level: 最大分解层数

    Returns:
        features: (N, F) 小波特征, F=8 对应第 3 层 8 个子带的能量
    """
    import pywt

    n_segments = segments.shape[0]
    feature_dim = 2 ** max_level  # 第 3 层有 8 个子带
    features = np.zeros((n_segments, feature_dim), dtype=np.float32)

    for i in range(n_segments):
        signal = segments[i]
        # 小波包分解
        wp = pywt.WaveletPacket(data=signal, wavelet=wavelet, mode='symmetric', maxlevel=max_level)

        # 提取第 max_level 层所有节点的能量
        nodes = wp.get_level(max_level, order='natural')
        for j, node in enumerate(nodes):
            if j < feature_dim:
                coeffs = node.data
                # 能量 = sum(coeffs^2)
                features[i, j] = np.sum(coeffs ** 2)

    return features


def preprocess_video_to_features(video_path, fps=30, window_size=1.0, step_size=0.5,
                                 wavelet='db4', max_level=3, detector='mediapipe'):
    """
    完整的视频→特征流水线

    Args:
        video_path: 视频文件路径
        fps: 目标帧率
        window_size: 滑动窗口大小 (秒)
        step_size: 滑动窗口步长 (秒)
        wavelet: 小波基函数
        max_level: 小波分解层数
        detector: 人脸检测器 ('mediapipe' 或 'dlib')

    Returns:
        features: (N, F) 小波特征
        n_segments: 段数量
    """
    # Step 1: 提取 EAR
    if detector == 'mediapipe':
        ear_sequence, actual_fps = extract_ear_mediapipe(video_path, target_fps=fps)
    elif detector == 'dlib':
        ear_sequence, actual_fps = extract_ear_dlib(video_path, target_fps=fps)
    else:
        raise ValueError(f"不支持的检测器: {detector}")

    # Step 2: 滑动窗口分割
    segments = sliding_window_segment(ear_sequence, actual_fps, window_size, step_size)

    # Step 3: 小波特征提取
    features = extract_wavelet_features(segments, wavelet, max_level)

    return features, segments.shape[0]


def preprocess_dataset(data_dir, output_dir, difficulty='easy', fps=30,
                       window_size=1.0, step_size=0.5, detector='mediapipe'):
    """
    批量预处理整个数据集

    Args:
        data_dir: Data_original 根目录
        output_dir: 特征保存目录
        difficulty: 难度 'easy' 或 'hard'
        fps: 目标帧率
        window_size: 滑动窗口大小 (秒)
        step_size: 步长 (秒)
        detector: 人脸检测器
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 发现所有受试者
    subjects = sorted([d.name for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()])
    print(f"发现 {len(subjects)} 个受试者: {subjects}")

    states = ['alert', 'sleepy']
    all_features = []
    all_labels = []
    all_subjects = []
    all_n_segments = []

    for subject in tqdm(subjects, desc="处理受试者"):
        for state in states:
            video_path = data_dir / subject / state / difficulty / 'training_video.mp4'
            if not video_path.exists():
                print(f"⚠️ 跳过: {video_path} 不存在")
                continue

            try:
                features, n_seg = preprocess_video_to_features(
                    video_path, fps=fps, window_size=window_size,
                    step_size=step_size, detector=detector
                )
                label = 0 if state == 'alert' else 1
                all_features.append(features)
                all_labels.extend([label] * n_seg)
                all_subjects.extend([int(subject)] * n_seg)
                all_n_segments.append(n_seg)

                print(f"  受试者 {subject}, {state}, {difficulty}: {n_seg} 段, 特征维度 {features.shape[1]}")
            except Exception as e:
                print(f"❌ 处理失败 {video_path}: {e}")
                continue

    if not all_features:
        raise RuntimeError("未成功处理任何视频")

    # 合并所有特征
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.array(all_labels, dtype=np.int64)
    all_subjects = np.array(all_subjects, dtype=np.int64)

    print(f"\n总计: {len(all_labels)} 段")
    print(f"  Alert: {np.sum(all_labels == 0)}, Sleepy: {np.sum(all_labels == 1)}")
    print(f"  特征形状: {all_features.shape}")

    # 保存
    save_prefix = output_dir / f"mdfg_{difficulty}"
    np.save(f"{save_prefix}_features.npy", all_features)
    np.save(f"{save_prefix}_labels.npy", all_labels)
    np.save(f"{save_prefix}_subjects.npy", all_subjects)

    # 保存元数据
    metadata = {
        'difficulty': difficulty,
        'fps': fps,
        'window_size': window_size,
        'step_size': step_size,
        'detector': detector,
        'n_subjects': len(subjects),
        'subject_ids': subjects,
        'feature_dim': all_features.shape[1],
        'total_segments': len(all_labels),
    }
    import json
    with open(f"{save_prefix}_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✅ 特征已保存到: {save_prefix}_*.npy")
    return all_features, all_labels, all_subjects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="视频预处理: 提取 EAR + 小波特征 (MDFG)")
    parser.add_argument('--data_dir', type=str, default="/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Data_original", help='Data_original 根目录')
    parser.add_argument('--output_dir', type=str, default="/data3/wangchangmiao/shenxy/Code/gaze/FatigueGuardData/Datapreprocess_mdfg_hard", help='特征保存目录')
    parser.add_argument('--difficulty', type=str, default='hard', choices=['easy', 'hard'],
                        help='任务难度')
    parser.add_argument('--fps', type=int, default=30, help='目标帧率')
    parser.add_argument('--window_size', type=float, default=1.0, help='滑动窗口大小 (秒)')
    parser.add_argument('--step_size', type=float, default=0.5, help='滑动窗口步长 (秒)')
    parser.add_argument('--detector', type=str, default='mediapipe', choices=['mediapipe', 'dlib'],
                        help='人脸检测器')
    parser.add_argument('--wavelet', type=str, default='db4', help='小波基函数')
    parser.add_argument('--max_level', type=int, default=3, help='小波分解层数')

    args = parser.parse_args()
    preprocess_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        difficulty=args.difficulty,
        fps=args.fps,
        window_size=args.window_size,
        step_size=args.step_size,
        detector=args.detector,
    )
