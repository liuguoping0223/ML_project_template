# -*- coding: utf-8 -*-

# src/evaluator.py
#import torch
#import torch.nn as nn
import pandas as pd
import os

import math
from sklearn.metrics import mean_squared_error, mean_absolute_error

def calculate_metrics(y_true, y_pred, dataset_name, inference_time):
    metrics = {
        'dataset': dataset_name,
        'inference_time_sec': inference_time,
        'samples': len(y_true) if y_true is not None else len(y_pred),
    }
    
    if y_true is not None and y_pred is not None:
        # 转换为NumPy（保持不变）
        if hasattr(y_pred, 'cpu'):
            y_pred = y_pred.cpu().detach().numpy()
        if hasattr(y_true, 'cpu'):
            y_true = y_true.cpu().detach().numpy()
        
        # 计算MSE
        mse_loss = mean_squared_error(y_true, y_pred)
        metrics['mse_loss'] = mse_loss
        
        # 直接对MSE开平方得到RMSE（你的方式）
        metrics['rmse_loss'] = math.sqrt(mse_loss)  # 新增此行
        
        # MAE（保持不变）
        metrics['mae_loss'] = mean_absolute_error(y_true, y_pred)
    else:
        metrics['mse_loss'] = None
        metrics['rmse_loss'] = None  # 新增此行
        metrics['mae_loss'] = None
    
    # 平均推理时间（保持不变）
    metrics['avg_inference_time_ms'] = (
        inference_time / metrics['samples'] * 1000 
        if metrics['samples'] > 0 else 0.0
    )
    
    return metrics

def save_metrics(metrics_list, save_path):
    """保存指标列表到CSV文件"""
    # 确保目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 转换为DataFrame并保存
    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.to_csv(save_path, index=False)
    
    # 打印保存信息
    print(f"评估指标已保存至: {save_path}")
    # 打印关键指标（可选）
    print("metrics:")
    for metrics in metrics_list:
        print(metrics)
        # 处理MSE值为None的情况
        #mse_str = f"{metrics['mse_loss']:.6f}" if metrics['mse_loss'] is not None else "无标签"
        # print(f"{metrics['dataset']}集 - MSE: {mse_str} "
        #       f"(推理时间: {metrics['inference_time_sec']:.6f}秒)")
    #print("metrics_list:\n",metrics_list)