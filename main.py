import time
import numpy as np
from pathlib import Path
import copy
import torch
from torch.utils.data import DataLoader, Subset, Dataset
from configs.config import get_config
from utils.reproducibility import set_global_seed, make_reproducible_split


class TransformSubset(Dataset):
    """Apply transforms lazily to items from a subset."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        item = self.subset[index]
        if isinstance(item, dict):
            image, label = item['image'], item['label']
            if self.transform:
                image = self.transform(image)
            return {'image': image, 'label': label, **{k: v for k, v in item.items() if k not in ['image', 'label']}}
        else:
            image, label = item
            if self.transform:
                image = self.transform(image)
            return {'image': image, 'label': label}

    def __len__(self):
        return len(self.subset)


def build_dataloader(dataset, args, shuffle):
    loader_kwargs = {
        'batch_size': args.batch_size,
        'shuffle': shuffle,
        'num_workers': args.num_workers,
        'pin_memory': torch.cuda.is_available(),
    }
    if args.num_workers > 0:
        loader_kwargs.update({'prefetch_factor': 2, 'persistent_workers': True})
    return DataLoader(dataset, **loader_kwargs)


def build_components(args, device, train_loader):
    from models.get_model import get_model
    from utils.basic import get_optimizer, get_scheduler
    from utils.loss_function import get_loss_function
    model = get_model(args.model_name, args.num_classes, args.checkpoint_path, device)
    optimizer = get_optimizer(
        args.optimizer_name,
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_scheduler(optimizer, args, train_loader)
    criterion = get_loss_function(args.loss_fn_name, device, label_smoothing=args.label_smoothing)
    return model, optimizer, scheduler, criterion


def create_observer(args, device, log_root):
    from utils.observer import RuntimeObserver
    return RuntimeObserver(
        log_dir=log_root,
        device=device,
        num_classes=args.num_classes,
        task="multiclass" if args.num_classes > 2 else "binary",
        average='macro' if args.num_classes > 2 else 'micro',
        patience=args.patience,
        hyperparameters=vars(args)
    )


def train_single_split(args, device, full_dataset, train_transform, val_transform):
    from engine.trainer import get_trainer
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    train_subset, val_subset = make_reproducible_split(full_dataset, [train_size, val_size], seed=args.seed)

    train_loader = build_dataloader(TransformSubset(train_subset, transform=train_transform), args, shuffle=True)
    val_loader = build_dataloader(TransformSubset(val_subset, transform=val_transform), args, shuffle=False)

    model, optimizer, scheduler, criterion = build_components(args, device, train_loader)
    observer = create_observer(args, device, args.save_dir)

    if observer.swanlab_logger.enabled:
        observer.swanlab_logger.log_sample_images(full_dataset, fold=0)

    trainer = get_trainer(
        args.trainer_name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=device,
        observer=observer,
        fold=0
    )
    trainer.run(args.epochs)

    if observer.swanlab_logger.enabled:
        observer.swanlab_logger.finish()


def train_k_fold(args, device, full_dataset, train_transform, val_transform):
    from sklearn.model_selection import KFold
    from engine.trainer import get_trainer
    print(f"Starting {args.k_fold}-Fold Cross Validation")
    kf = KFold(n_splits=args.k_fold, shuffle=True, random_state=args.seed)
    best_train_eval_dict = {}
    last_observer = None

    for fold, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
        print(f"\n============================")
        print(f"🔥 开始训练 Fold {fold + 1} / {args.k_fold}")
        print("============================\n")

        train_subset = Subset(full_dataset, train_idx)
        val_subset = Subset(full_dataset, val_idx)

        train_loader = build_dataloader(TransformSubset(train_subset, transform=train_transform), args, shuffle=True)
        val_loader = build_dataloader(TransformSubset(val_subset, transform=val_transform), args, shuffle=False)

        model, optimizer, scheduler, criterion = build_components(args, device, train_loader)
        observer = create_observer(args, device, args.save_dir)
        last_observer = observer

        if fold == 0 and observer.swanlab_logger.enabled:
            observer.swanlab_logger.log_sample_images(full_dataset, fold=fold)
        elif observer.swanlab_logger.enabled:
            observer.swanlab_logger._images_logged = True

        trainer = get_trainer(
            args.trainer_name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            observer=observer,
            fold=fold + 1
        )
        trainer.run(args.epochs)
        best_train_eval_dict[fold + 1] = copy.deepcopy(observer.best_dicts)

    print("\nK-Fold Cross Validation Complete.")
    print("Best Results per Fold:")
    for fold, results in best_train_eval_dict.items():
        print(f"Fold {fold}: {results}")

    if last_observer and last_observer.swanlab_logger.enabled:
        last_observer.swanlab_logger.finish()


# ==============================================================================
# MDFG 训练入口
# ==============================================================================

def run_mdfg_training(args, device):
    """
    MDFG (Multi-Dimensional Fine-Grained Modeling) 训练入口

    流程:
    1. 加载预处理特征 (如未预处理, 先执行视频预处理)
    2. 按受试者划分训练/验证/测试集
    3. 运行 MDFG 三阶段流水线 (含 K-fold 或 LOSO)
    """
    from mdfg_pipeline import run_mdfg_experiment

    feature_dir = args.feature_dir
    difficulty = getattr(args, 'difficulty', 'easy')

    # 加载预处理特征
    prefix = str(Path(feature_dir) / f"mdfg_{difficulty}")
    features_path = f"{prefix}_features.npy"
    labels_path = f"{prefix}_labels.npy"
    subjects_path = f"{prefix}_subjects.npy"

    print(f"\n加载 MDFG 预处理特征:")
    print(f"  特征文件: {features_path}")
    print(f"  标签文件: {labels_path}")
    print(f"  受试者文件: {subjects_path}")

    if not Path(features_path).exists():
        raise FileNotFoundError(
            f"预处理特征不存在: {features_path}\n"
            f"请先运行视频预处理:\n"
            f"  python preprocessing/preprocess_video.py "
            f"--data_dir {args.data_dir} --output_dir {feature_dir} "
            f"--difficulty {difficulty}"
        )

    features = np.load(features_path)
    labels = np.load(labels_path)
    subjects = np.load(subjects_path)

    print(f"  特征形状: {features.shape}")
    print(f"  标签分布: Alert={np.sum(labels == 0)}, Fatigue={np.sum(labels == 1)}")
    print(f"  受试者: {sorted(set(subjects))}")

    # 构建配置字典
    config = vars(args)

    # 运行 MDFG 实验
    results = run_mdfg_experiment(
        features=features,
        labels=labels,
        subjects=subjects,
        config=config,
        device=device,
        save_dir=args.save_dir
    )

    return results


# ==============================================================================
# MIGCN 训练入口
# ==============================================================================

def run_migcn_training(args, device):
    """
    MIGCN (Multi-Information Graph Convolutional Network) 训练入口
    论文: Prior knowledge-guided multi-information graph convolutional network
          for driver drowsiness detection (ESWA 2025)

    流程:
    1. 加载预提取的多源特征 (ResNet-18, K=6 区域, D=64 维)
    2. 按受试者划分训练/验证/测试集
    3. 运行 MIGCN 训练流水线 (K-Fold 或 LOSO)
       - 每 epoch: K-means 聚类 → MIRM (注意力+时间+均值) → GCN → 融合 → 分类
    """
    from migcn_pipeline import run_migcn_experiment

    feature_dir = args.feature_dir
    difficulty = getattr(args, 'difficulty', 'easy')

    # 加载预处理特征
    prefix = str(Path(feature_dir) / f"migcn_{difficulty}")
    features_path = f"{prefix}_features.npy"
    labels_path = f"{prefix}_labels.npy"
    subjects_path = f"{prefix}_subjects.npy"

    print(f"\n加载 MIGCN 预处理特征:")
    print(f"  特征文件: {features_path}")
    print(f"  标签文件: {labels_path}")
    print(f"  受试者文件: {subjects_path}")

    if not Path(features_path).exists():
        raise FileNotFoundError(
            f"预处理特征不存在: {features_path}\n"
            f"请先运行 MIGCN 视频预处理:\n"
            f"  python preprocessing/preprocess_video_migcn.py "
            f"--data_dir {args.data_dir} --output_dir {feature_dir} "
            f"--difficulty {difficulty}"
        )

    features = np.load(features_path)
    labels = np.load(labels_path)
    subjects = np.load(subjects_path)

    print(f"  特征形状: {features.shape}")
    print(f"  标签分布: Alert={np.sum(labels == 0)}, Fatigue={np.sum(labels == 1)}")
    print(f"  受试者: {sorted(set(subjects))}")

    # 构建配置字典
    config = vars(args)

    # 运行 MIGCN 实验
    results = run_migcn_experiment(
        features=features,
        labels=labels,
        subjects=subjects,
        config=config,
        device=device,
        save_dir=args.save_dir
    )

    return results


def main():
    args = get_config()
    set_global_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 根据 training_type 路由到不同训练入口
    training_type = getattr(args, 'training_type', 'image_classification')

    if training_type == 'mdfg':
        # MDFG 特征级训练流水线
        start_time = time.time()
        run_mdfg_training(args, device)
    elif training_type == 'migcn':
        # MIGCN 图卷积网络训练流水线
        start_time = time.time()
        run_migcn_training(args, device)
    else:
        # 原有图像分类训练流水线
        from data.dataset import get_transforms, get_dataset
        transforms = get_transforms(args.img_size)
        train_transform = transforms['train_transforms']
        val_transform = transforms['validation_transforms']

        full_dataset = get_dataset(
            args.dataset_name,
            img_dir=args.data_dir,
            labels_file=args.train_eval_label_file_path,
            transform=None
        )
        print(f"Total images in full dataset: {len(full_dataset)}")

        start_time = time.time()
        if args.k_fold and args.k_fold > 1:
            train_k_fold(args, device, full_dataset, train_transform, val_transform)
        else:
            train_single_split(args, device, full_dataset, train_transform, val_transform)

    end_time = time.time()
    total_seconds = end_time - start_time
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    print(f"\nTotal training time: {hours}h {minutes}m {seconds}s")


if __name__ == '__main__':
    main()
