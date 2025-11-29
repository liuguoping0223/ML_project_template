# src/utils.py
import platform
import subprocess
import torch
import torch.distributed as dist
import matplotlib.pyplot as plt
import os

import subprocess
import re

def count_parameters(model):
    """统计模型参数数量（总参数+可训练参数）"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def print_device_info(rank, use_cpu):
    """打印设备信息（CPU/GPU型号、数量等）"""
    if rank != 0:
        return  # 仅主进程打印
    
    print("\n===== 运行设备信息 =====")
    print(f"操作系统: {platform.system()} {platform.release()}")
    
    # CPU信息
    try:
        if platform.system() == "Linux":
            cpu_info = subprocess.check_output(
                "lscpu | grep 'Model name' | cut -d: -f2 | sed -e 's/^ *//'", 
                shell=True
            ).decode().strip()
        else:
            cpu_info = platform.processor()
        print(f"CPU型号: {cpu_info}")
    except:
        print(f"CPU型号: 无法获取")
    
    # 设备模式
    if use_cpu:
        print("运行模式: CPU")
    else:
        if torch.cuda.is_available():
            print(f"GPU数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"GPU {i}: {props.name} (显存: {props.total_memory / (1024**3):.2f} GB)")
            print(f"CUDA版本: {torch.version.cuda}")
            print(f"cuDNN版本: {torch.backends.cudnn.version()}")
        else:
            print("运行模式: CPU (未找到GPU)")
    
    print(f"PyTorch版本: {torch.__version__}")
    print("=======================\n")


def setup_distributed(rank, world_size, use_cpu):
    """初始化分布式训练环境（仅GPU模式需要）"""
    if use_cpu:
        return
    # 配置主节点地址和端口
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_distributed(use_cpu):
    """清理分布式训练环境（仅GPU模式需要）"""
    if not use_cpu and dist.is_initialized():
        dist.destroy_process_group()

def plot_training_metrics(train_losses, val_losses, learning_rates, save_path):
    """Plot and save training metrics charts"""
    # Create a figure for loss curves
    plt.figure(figsize=(12, 5))
    
    # Left subplot: Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss', color='blue', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', color='orange', linewidth=2)
    plt.title('Training and Validation Loss Curves', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    
    # Right subplot: Learning rate changes
    plt.subplot(1, 2, 2)
    plt.plot(learning_rates, label='Learning Rate', color='green', linewidth=2)
    plt.title('Learning Rate Schedule', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save combined chart
    loss_curve_path = f"{save_path}/loss_curve.png"
    plt.savefig(loss_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Combined chart saved to: {loss_curve_path}")
    
    # Save standalone loss curve (for quick review)
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='blue', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', color='orange', linewidth=2)
    plt.title('Training and Validation Loss Curves', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    loss_curve_simple_path = f"{save_path}/loss_curve_simple.png"
    plt.savefig(loss_curve_simple_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Simple loss chart saved to: {loss_curve_simple_path}")

def get_available_gpus(max_memory_usage=0.2, max_gpu_util=0.1):
    """
    自动检测空闲GPU（内存使用率<max_memory_usage，负载<max_gpu_util）
    返回可用GPU编号列表（如[0,1,2]）
    """
    if not torch.cuda.is_available():
        return []
    
    # 调用nvidia-smi获取GPU信息
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            encoding="utf-8"
        )
    except subprocess.CalledProcessError:
        print("无法获取GPU信息，将使用所有可见GPU")
        return list(range(torch.cuda.device_count()))
    
    available_gpus = []
    for line in result.strip().split("\n"):
        if not line:
            continue
        # 解析每行：index, memory_used, memory_total, utilization.gpu
        parts = re.split(r",\s*", line.strip())
        if len(parts) != 4:
            continue
        
        gpu_index = int(parts[0])
        mem_used = int(parts[1])
        mem_total = int(parts[2])
        gpu_util = int(parts[3]) / 100  # 转为0-1范围
        
        # 计算内存使用率
        mem_usage = mem_used / mem_total
        
        # 判断是否空闲
        if mem_usage < max_memory_usage and gpu_util < max_gpu_util:
            available_gpus.append(gpu_index)
    
    return available_gpus

def auto_setup_gpus():
    """自动设置可用GPU到环境变量CUDA_VISIBLE_DEVICES"""
    available_gpus = get_available_gpus()
    if not available_gpus:
        print("未检测到空闲GPU，将使用CPU")
        return False  # 无可用GPU，返回False
    
    # 设置环境变量，限制PyTorch只能看到这些GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, available_gpus))
    print(f"自动检测到空闲GPU：{available_gpus}，已设置为可用设备")
    return True  # 有可用GPU，返回True