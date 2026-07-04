import argparse
import json
from pathlib import Path
from datetime import datetime
from configs.experiments_object import experiments

class Config:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='Deep Learning Classification Project')

        # Experiment
        self.parser.add_argument('--exp_name', type=str, default='CIFAR10_with_resNet34', help='Experiment name')

    def parse(self):
        args = self.parser.parse_args()

        # Load experiment config from dictionary
        if args.exp_name in experiments:
            exp_config = experiments[args.exp_name]
            print(f"Loading configuration for experiment: {args.exp_name}")
            for key, value in exp_config.items():
                setattr(args, key, value)
        else:
            raise ValueError(f"Experiment '{args.exp_name}' not found in experiments dictionary. Please check configs/experiments_object.py")

        # Ensure output_dir exists in args
        if not hasattr(args, 'output_dir'):
            args.output_dir = './outputs'

        # Create output directory with timestamp
        timestamp = str(datetime.now().strftime('%Y%m%d_%H%M%S'))
        save_path = f"{args.output_dir}_{timestamp}_{args.exp_name}/"
        Path(save_path).mkdir(exist_ok=True, parents=True)
        args.save_dir = str(save_path)
        args.k_fold = getattr(args, 'k_fold', 1)

        # 保存实验配置到结果文件夹 (方便后续查看)
        _save_config_to_dir(args, save_path)

        return args


def _save_config_to_dir(args, save_path):
    """将实验配置保存为 JSON 文件到结果目录"""
    config_dict = {}
    for key, value in vars(args).items():
        try:
            json.dumps(value)
            config_dict[key] = value
        except (TypeError, ValueError):
            config_dict[key] = str(value)

    config_file = Path(save_path) / 'experiment_config.json'
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    print(f"✅ 实验配置已保存到: {config_file}")


def get_config():
    config = Config()
    return config.parse()
