# -*- coding: utf-8 -*-

# src/data_loader.py
import os
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.model_selection import train_test_split
from src.metadata import FEATURE_COLUMNS,TARGET_COLUMNS  # 引入特征列定义，避免硬编码

def load_data(config):
    """加载并预处理数据"""
    # 从配置中获取路径
    data_path = config['data_path']
    train_file = config['train_file']
    test_file = config['test_file']
    valid_file = config['valid_file']
    file_tr_key = train_file.replace('.csv', '')
    file_ts_key = test_file.replace('.csv', '')
    
    # 加载数据
    try:
        df_tr = pd.read_csv(os.path.join(data_path, train_file), sep='\s+')
        df_ts = pd.read_csv(os.path.join(data_path, test_file), sep='\s+')
    except FileNotFoundError as e:
        print(f"错误：数据文件未找到 - {e}")
        raise
    
    print(f"训练集形状：{df_tr.shape}")
    print(f"测试集形状：{df_ts.shape}")
    
    # 定义特征列和目标列（使用元数据中的特征列定义）
    X_name = FEATURE_COLUMNS
    Y_name = TARGET_COLUMNS
    print(f"特征列: {X_name}")
    print(f"目标列: {Y_name}")
    
    # 提取特征和目标值
    X_train, y_train = df_tr[X_name].values, df_tr[Y_name].values
    X_test = df_ts[X_name].values  # 测试集特征
    y_test = df_ts[Y_name].values if Y_name[0] in df_ts.columns else None  # 测试集标签（可能不存在）
    
    # 处理验证集
    if valid_file is not None:
        df_val = pd.read_csv(os.path.join(data_path, valid_file), sep='\s+') 
        print(f"使用独立验证集，形状：{df_val.shape}")
        X_val, y_val = df_val[X_name].values, df_val[Y_name].values
    else:
        # 从训练集拆分验证集（更合理的做法）
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, 
            test_size=config.get('val_split_ratio', 0.2), 
            random_state=42
        )
        print(f"未提供验证集，从训练集中拆分 {config.get('val_split_ratio', 0.2)*100}% 作为验证集")
    
    print(f"\n数据形状：")
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_val: {y_val.shape}, y_test: {y_test.shape if y_test is not None else '未知（无标签）'}")
    
    # 特征缩放（仅用训练集拟合，应用于所有数据集）
    x_scaler = None
    if config.get('scale_x', True):  # 默认为True
        print("启用特征 X 的标准化...")
        x_scaler = StandardScaler()
        X_train_scaled = x_scaler.fit_transform(X_train)
        X_val_scaled = x_scaler.transform(X_val)
        X_test_scaled = x_scaler.transform(X_test)
    else:
        print("不启用特征 X 的标准化...")
        X_train_scaled = X_train
        X_val_scaled = X_val
        X_test_scaled = X_test
    
    # 目标值缩放（仅对训练集和验证集处理，测试集标签不处理）
    y_scaler = None
    y_train_scaled = y_train
    y_val_scaled = y_val
    
    if config.get('scale_y', True):  # 默认为True
        print("启用目标变量 y 的标准化（仅训练集和验证集）...")
        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train)  # 仅用训练集拟合
        y_val_scaled = y_scaler.transform(y_val)          # 验证集使用训练集的scaler
        # 测试集标签不进行标准化（保持原始分布）
    
    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train_scaled)
    X_val_tensor = torch.FloatTensor(X_val_scaled)
    y_val_tensor = torch.FloatTensor(y_val_scaled)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_test_tensor = torch.FloatTensor(y_test) if y_test is not None else None  # 测试集标签张量（可能为None）
    
    # 返回所有需要的数据
    return (
        X_train_tensor, y_train_tensor, 
        X_val_tensor, y_val_tensor, 
        X_test_tensor, y_test_tensor,
        config.get('scale_x', True),
        config.get('scale_y', True),
        x_scaler, y_scaler,
        df_tr, df_ts, file_tr_key, file_ts_key,
        data_path
        )
    