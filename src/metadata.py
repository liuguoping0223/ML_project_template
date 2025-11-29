# -*- coding: utf-8 -*-
import numpy as np 
#import yaml

# src/metadata.py

# 特征列名（显式定义）
FEATURE_COLUMNS = ['X','Y','beta_4']#['period', 'height', 'duty_cycle', 'theta']

# 目标列名（可显式定义，也可通过函数动态获取）
# 方式1：固定目标列（适合目标列不变的场景）
TARGET_COLUMNS = ['E_tot']#['R-2', 'R-1', 'R0', 'R1', 'R2', 'T-2', 'T-1', 'T0', 'T1', 'T2']
#%%
# 方式2：动态获取（兼容目标列可能变化的场景）
def get_target_columns(train_df):
    """从训练数据中提取目标列（排除特征列）"""
    return [col for col in train_df.columns if col not in FEATURE_COLUMNS]
