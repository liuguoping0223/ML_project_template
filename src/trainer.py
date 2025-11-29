# -*- coding: utf-8 -*-

# src/trainer.py
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import os
import csv
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
import pandas as pd
from .model import MultiOutputNet
from .utils import count_parameters, setup_distributed, cleanup_distributed, print_device_info, auto_setup_gpus
from .utils import plot_training_metrics
from .predictor import predict  # 仅用于训练后可选的预测评估


def train_model(rank, world_size, use_cpu, data_args, config):
    """训练模型（移除对测试集标签的依赖，专注训练和验证）"""
    try:
        # 解析数据参数（忽略测试集标签y_test_scaled）
        # (X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, X_test_scaled, _,  # 测试集标签用_忽略
        #  scale_x, scale_y, df_tr, df_ts, x_scaler, y_scaler, file_tr_key, file_ts_key, file_path) = data_args
        (X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor,
        scale_x, scale_y, x_scaler, y_scaler,
        df_tr, df_ts, file_tr_key, file_ts_key,
        data_path) = data_args
        
        # 解析配置参数
        epochs = config['epochs']
        batch_size_cpu = config['batch_size_cpu']
        batch_size_gpu = config['batch_size_gpu']
        patience = config['early_stopping_patience']
        initial_lr = config['initial_lr']
        hidden_sizes = config['hidden_sizes']
        dropout_rate = config['dropout_rate']
        weight_decay = config['weight_decay']
        model_save_path = config['model_save_path']
        prediction_path = config['prediction_path']
        metrics_path = config['metrics_path']
        
        # 创建保存目录
        os.makedirs(model_save_path, exist_ok=True)
        
        # 初始化分布式环境
        setup_distributed(rank, world_size, use_cpu)
        
        # 日志信息（仅主进程）
        if rank == 0:
            print(f"使用 {'CPU' if use_cpu else f'{world_size}个GPU (DDP)'} 训练")
            writer = SummaryWriter(log_dir=model_save_path)
            print(f"TensorBoard日志已保存至: {model_save_path}")
            print(f"可使用命令: tensorboard --logdir={model_save_path} 查看")
            
        if not use_cpu:
            print(f"进程 {rank}/{world_size} 绑定 GPU {rank}")
        
        # 数据加载器（仅训练集需要）
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        if use_cpu:
            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size_cpu,
                shuffle=True,
                pin_memory=False,
                num_workers=2
            )
        else:
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size_gpu,
                sampler=train_sampler, 
                pin_memory=True,
                num_workers=4
            )
        
        # 设备选择
        device = torch.device('cpu') if use_cpu else torch.device(f'cuda:{rank}')
        
        # 创建模型
        model = MultiOutputNet(
            input_size=X_train_tensor.shape[1],
            output_size=y_train_tensor.shape[1],
            hidden_sizes=hidden_sizes,
            dropout_rate=dropout_rate
        ).to(device)
        
        # 多GPU包装
        if not use_cpu:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=False)
        
        # 训练参数
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=initial_lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=patience//2)
        scaler = torch.amp.GradScaler() if not use_cpu else None
        
        # 训练状态
        best_val_loss = float('inf')
        counter = 0
        early_stop = False
        
        # 存储损失值用于绘图和CSV保存
        train_losses = []
        val_losses = []
        learning_rates = []
        metrics_csv_path = os.path.join(model_save_path, "training_metrics.csv")
        
        print("\n===== 开始训练 =====")
        for epoch in range(epochs):
            if early_stop:
                break
            
            # 训练阶段
            model.train()
            if not use_cpu:
                train_sampler.set_epoch(epoch)
            running_loss = 0.0
            
            for inputs, targets in train_loader:
                inputs = inputs.to(device, non_blocking=not use_cpu)
                targets = targets.to(device, non_blocking=not use_cpu)
                
                optimizer.zero_grad()
                if not use_cpu:
                    with torch.amp.autocast(device_type='cuda'):
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                del inputs, targets, outputs, loss
            
            # 聚合损失
            if use_cpu:
                epoch_train_loss = running_loss / len(train_dataset)
            else:
                local_loss = torch.tensor(running_loss, device=device)
                dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)
                epoch_train_loss = local_loss.item() / len(train_dataset)
            
            # 当前学习率
            current_lr = optimizer.param_groups[0]['lr']
            
            # 验证阶段（仅主进程）
            if rank == 0:
                # 记录训练损失和学习率
                train_losses.append(epoch_train_loss)
                learning_rates.append(current_lr)
                
                model.eval()
                with torch.no_grad():
                    X_val_gpu = X_val_tensor.to(device)
                    y_val_gpu = y_val_tensor.to(device)
                    if not use_cpu:
                        with torch.amp.autocast(device_type='cuda'):
                            y_val_pred = model(X_val_gpu)
                            epoch_val_loss = criterion(y_val_pred, y_val_gpu).item()
                    else:
                        y_val_pred = model(X_val_gpu)
                        epoch_val_loss = criterion(y_val_pred, y_val_gpu).item()
                
                # 记录验证损失
                val_losses.append(epoch_val_loss)
                
                # 日志
                print(f"Epoch [{epoch+1}/{epochs}], "
                      f"Train Loss: {epoch_train_loss:.6f}, "
                      f"Val Loss: {epoch_val_loss:.6f}, "
                      f"LR: {current_lr:.6f}")
                
                # 保存指标到CSV
                with open(metrics_csv_path, 'a', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    if epoch == 0:
                        csv_writer.writerow(['Epoch', 'Train Loss', 'Val Loss', 'Learning Rate'])
                    csv_writer.writerow([epoch+1, epoch_train_loss, epoch_val_loss, current_lr])
                
                # 写入TensorBoard
                writer.add_scalar("Loss/Train", epoch_train_loss, epoch)
                writer.add_scalar("Loss/Val", epoch_val_loss, epoch)
                writer.add_scalar("LearningRate", current_lr, epoch)
                
                # 学习率调度和早停逻辑
                scheduler.step(epoch_val_loss)
                if epoch_val_loss < best_val_loss:
                    best_val_loss = epoch_val_loss
                    save_model = model.module if not use_cpu else model
                    torch.save({
                        'epoch': epoch+1,
                        'model_state_dict': save_model.state_dict(),
                        'best_val_loss': best_val_loss,
                        'hidden_sizes': save_model.hidden_sizes,
                        'dropout_rate': save_model.dropout_rate,
                        'input_size': X_train_tensor.shape[1],
                        'output_size': y_train_tensor.shape[1]
                    }, os.path.join(model_save_path, "best_MLP_model.pth"))
                    print(f"最佳模型更新：Epoch {epoch+1}, Val Loss: {best_val_loss:.6f}")
                    counter = 0
                else:
                    counter += 1
                    if counter >= patience:
                        print(f"\n早停触发！连续{patience}个epoch验证损失无改善")
                        early_stop = True
            
            # 同步早停信号
            if not use_cpu:
                early_stop_tensor = torch.tensor([1 if early_stop else 0], device=device, dtype=torch.int32)
                dist.broadcast(early_stop_tensor, src=0)
                early_stop = (early_stop_tensor.item() == 1)
        
        # 训练完成（仅主进程）
        if rank == 0:
            # 绘制并保存损失曲线
            plot_training_metrics(train_losses, val_losses, learning_rates, model_save_path)
            writer.close()
            
            print("\n===== 训练完成 =====")
            batch_size = train_loader.batch_size
            optimizer_name = optimizer.__class__.__name__
            lr = optimizer.param_groups[0]['lr']
            
            # 模型信息
            print("\n===== 模型结构 =====")
            print(model.module if not use_cpu else model)
            total_params, trainable_params = count_parameters(model.module if not use_cpu else model)
            print(f"\n总参数: {total_params:,}")
            print(f"可训练参数: {trainable_params:,}")
            print(f"参数规模: {total_params * 4 / (1024**2):.2f} MB (float32)")
            
            # 保存配置
            model_config = {
                "隐藏层尺寸": (model.module.hidden_sizes if not use_cpu else model.hidden_sizes),
                "dropout率": (model.module.dropout_rate if not use_cpu else model.dropout_rate),
                "输入/输出维度": f"{X_train_tensor.shape[1]}/{y_train_tensor.shape[1]}",
                "优化器": optimizer_name,
                "初始/最终学习率": f"{initial_lr}/{lr}",
                "权重衰减系数": optimizer.param_groups[0]['weight_decay'],
                "损失函数": criterion.__class__.__name__,
                "训练轮次": epochs,
                "早停阈值": patience,
                "批大小": batch_size,
                "运行模式": "CPU" if use_cpu else f"GPU ({world_size}卡)",
                "最佳验证损失": best_val_loss,
                "训练指标CSV路径": metrics_csv_path,
                "TensorBoard日志路径": model_save_path
            }
            with open(f"{model_save_path}/model_config.txt", "w", encoding="utf-8") as f:
                f.write("===== 模型配置 ====\n")
                for k, v in model_config.items():
                    f.write(f"{k}: {v}\n")
            
            # 训练后预测（仅使用训练集和测试集特征，不依赖测试集标签）
            model_to_eval = model.module if not use_cpu else model
            model_to_eval.load_state_dict(torch.load(f"{model_save_path}/best_MLP_model.pth", map_location=device)['model_state_dict'])
            model_to_eval.eval()
            predict(
                model_to_eval, device, data_args,
                # X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor, 
                # df_tr, df_ts, scale_x, scale_y, y_scaler, file_tr_key, file_ts_key,
                use_cpu=use_cpu, is_training=True,
                prediction_path=prediction_path, metrics_path=metrics_path,
                predict_train=True
            )
            print_device_info(rank, use_cpu)
    
    except Exception as e:
        print(f"进程 {rank} 错误: {e}")
    finally:
        cleanup_distributed(use_cpu)
        if rank == 0:
            return True
    return False

def start_training(use_cpu, data_args, config):
    """启动训练（自动检测空闲GPU）"""
    if use_cpu:
        train_model(0, 1, use_cpu, data_args, config)
    else:
        # 自动检测空闲GPU
        has_available_gpu = auto_setup_gpus()
        if not has_available_gpu:
            print("切换到CPU训练")
            train_model(0, 1, True, data_args, config)
            return
        
        # 检测到可用GPU后，获取实际可用数量
        world_size = torch.cuda.device_count()
        print(f"使用自动检测到的{world_size}个GPU进行训练")
        
        import torch.multiprocessing as mp
        mp.spawn(train_model, args=(world_size, use_cpu, data_args, config), nprocs=world_size, join=True)
