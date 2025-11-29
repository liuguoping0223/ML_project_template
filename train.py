# -*- coding: utf-8 -*-

# train.py
import argparse
import torch
import yaml
from src.data_loader import load_data
from src.trainer import start_training

def main1():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练模型')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu')
    args = parser.parse_args()
    
    # 加载配置
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    data_args = load_data(config)
    
    # 判断设备
    cuda_available = torch.cuda.is_available()
    use_cpu = (args.device == 'cpu') or (args.device == 'gpu' and not cuda_available)
    
    # 启动训练
    print(f"===== 开始训练（设备: {'CPU' if use_cpu else 'GPU'}） =====")
    start_training(use_cpu, data_args, config)  # 传入配置参数
    
def main():
    # 解析命令行参数（允许不指定device，从配置文件读取）
    parser = argparse.ArgumentParser(description='训练模型')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default=None,
                       help='指定设备（优先于配置文件，不指定则使用config.yaml中的设置）')
    args = parser.parse_args()
    
    # 加载配置
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 确定设备来源：命令行 > 配置文件 > 默认值
    device_from_cli = args.device
    device_from_config = config.get('training', {}).get('device', 'gpu')  # 从配置文件读取
    target_device = device_from_cli if device_from_cli is not None else device_from_config
    
    # 加载数据
    data_args = load_data(config)
    
    # 判断实际可用设备
    cuda_available = torch.cuda.is_available()
    use_cpu = (target_device == 'cpu') or (target_device == 'gpu' and not cuda_available)
    
    # 启动训练
    print(f"===== 开始训练（设备: {'CPU' if use_cpu else 'GPU'}） =====")
    start_training(use_cpu, data_args, config)

if __name__ == "__main__":
    main()

