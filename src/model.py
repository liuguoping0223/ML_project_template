# -*- coding: utf-8 -*-

# src/model.py
import torch.nn as nn


class MultiOutputNet(nn.Module):
    def __init__(self, input_size, output_size, hidden_sizes=None, dropout_rate=0.2):
        super(MultiOutputNet, self).__init__()
        if hidden_sizes is None:
            hidden_sizes = [128, 128, 128]  # 默认隐藏层结构
        self.hidden_sizes = hidden_sizes  # 保存隐藏层信息，用于模型保存/加载
        self.dropout_rate = dropout_rate  # 保存dropout率
        
        # 构建网络层
        layers = []
        # 输入层到第一个隐藏层
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.Dropout(dropout_rate))
        layers.append(nn.ReLU())
        
        # 中间隐藏层
        for i in range(len(hidden_sizes) - 1):
            layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i+1]))
            layers.append(nn.Dropout(dropout_rate))
            layers.append(nn.ReLU())
        
        # 输出层
        layers.append(nn.Linear(hidden_sizes[-1], output_size))
        
        # 组合成序列网络
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """前向传播计算"""
        return self.network(x)

