# -*- coding: utf-8 -*-

# src/predictor.py
import os
import time
import torch
import pandas as pd
from .model import MultiOutputNet
from .evaluator import calculate_metrics, save_metrics  # 引入评估模块
from src.metadata import TARGET_COLUMNS  # 目标列定义

# def predict(model, device, X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor,\
#             df_tr, df_ts, scale_x, scale_y, y_scaler, file_tr_key, file_ts_key,\
#             use_cpu=True, is_training=False, \
#             prediction_path=None, metrics_path=None, predict_train=False):
def predict(model, device, data_args, use_cpu=True, is_training=False, \
            prediction_path=None, metrics_path=None, predict_train=False):
    """预测函数（专注于预测逻辑，评估依赖外部模块）"""   
    
    (X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor,
    scale_x, scale_y, x_scaler, y_scaler, df_tr, df_ts, file_tr_key, file_ts_key,
    data_path) = data_args
    
    def predict_and_save(X_tensor, df_original, file_suffix):
        """内部函数：执行推理并保存预测结果"""
        with torch.no_grad():
            X_gpu = X_tensor.to(device)
            
            # 推理逻辑（区分CPU/GPU和训练/预测模式）
            if use_cpu and not is_training:
                # 独立预测（CPU单线程）
                for _ in range(3):  # 预热
                    _ = model(X_gpu)
                start_time = time.time()
                y_pred_scaled = model(X_gpu)
            elif use_cpu and is_training:
                # 训练后评估（CPU多线程）
                start_time = time.time()
                y_pred_scaled = model(X_gpu)
            else:
                # GPU推理（自动混合精度）
                with torch.amp.autocast(device_type='cuda'):
                    for _ in range(3):  # 预热
                        _ = model(X_gpu)
                    torch.cuda.synchronize()
                    start_time = time.time()
                    y_pred_scaled = model(X_gpu)
                    torch.cuda.synchronize()
            
            inference_time = time.time() - start_time
            
            # 反标准化（根据配置决定是否恢复原始尺度）
            y_pred_scaled_np = y_pred_scaled.cpu().numpy()
            if scale_y and y_scaler is not None:
                y_pred = y_scaler.inverse_transform(y_pred_scaled_np)
            else:
                y_pred = y_pred_scaled_np
            
            # 保存预测结果（与原始数据拼接）
            Y_name = TARGET_COLUMNS
            df_pred = pd.DataFrame(y_pred, columns=[f'{y}_pred' for y in Y_name])
            df_output = pd.concat([df_original.reset_index(drop=True), df_pred], axis=1)
            
            # 确保预测路径存在
            os.makedirs(prediction_path, exist_ok=True)
            output_path = os.path.join(prediction_path, f"{file_suffix}_MLP.csv")
            df_output.to_csv(output_path, index=False)
            
            # 日志输出
            samples = len(X_tensor)
            print(f"{file_suffix}预测结果保存至: {output_path}")
            print(f"{file_suffix}推理时间: {inference_time:.6f}秒")
            print(f"{file_suffix}单样本平均推理时间: {inference_time/samples*1000:.6f}毫秒")
            
            return y_pred, inference_time
    
    # 处理训练集预测（可选）
    train_metrics = None
    if predict_train and X_train_tensor is not None:
        y_train_pred, train_time = predict_and_save(X_train_tensor, df_tr, file_tr_key)
        # 调用评估模块计算训练集指标
        df_tr[TARGET_COLUMNS].values.shape
        train_metrics = calculate_metrics(
            y_true=df_tr[TARGET_COLUMNS].values,
            y_pred=y_train_pred,
            dataset_name='train',
            inference_time=train_time
        )
    else:
        print("跳过训练集预测（应用模式）")
    # 处理测试集预测（必选）
    y_test_pred, test_time = predict_and_save(X_test_tensor, df_ts, file_ts_key)
    y_test_true = df_ts[TARGET_COLUMNS].values if set(TARGET_COLUMNS).issubset(df_ts.columns) else None
    # 调用评估模块计算测试集指标
    test_metrics = calculate_metrics(
        y_true=y_test_true,
        y_pred=y_test_pred,
        dataset_name='test',
        inference_time=test_time
    )
    
    # 整理所有指标并保存
    metrics_list = []
    if train_metrics:
        metrics_list.append(train_metrics)
    metrics_list.append(test_metrics)
    #print("metrics_list:\n",metrics_list)
    
    # 调用评估模块保存指标文件
    save_metrics(
        metrics_list=metrics_list,
        save_path=os.path.join(metrics_path, "MLP_performance_metrics.csv")
    )

def load_and_predict_cpu(data_args, config, predict_train=False):
    """加载模型并启动预测（入口函数）"""
    # 强制单CPU配置（预测阶段通常轻量，避免GPU资源占用）
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 屏蔽GPU
    
    # 模式日志
    print("当前模式：加载模型预测（强制使用单个CPU核心）")
    if not predict_train:
        print("应用模式：仅预测测试集，不计算训练集指标")
    
    # 解析数据参数
    (X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, X_test_scaled, y_test_scaled,
     scale_x, scale_y, df_tr, df_ts, x_scaler, y_scaler, file_tr_key, file_ts_key, _) = data_args
    
    # 从配置读取路径（与优化后的config.yaml对应）
    model_save_path = config['model_save_path']
    prediction_path = config['prediction_path']
    metrics_path = config['metrics_path']
    
    # 检查模型文件
    model_path = os.path.join(model_save_path, "best_MLP_model.pth")
    if not os.path.exists(model_path):
        print(f"错误：未找到模型文件 {model_path}")
        return False
    
    # 加载模型
    device = torch.device('cpu')
    print(f"加载模型：{model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model = MultiOutputNet(
        input_size=checkpoint['input_size'],
        output_size=checkpoint['output_size'],
        hidden_sizes=checkpoint['hidden_sizes'],
        dropout_rate=checkpoint['dropout_rate']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()  # 切换到评估模式
    
    # 执行预测
    print(f"\n使用设备: {device} 进行预测")
    predict(
        model=model, device=device, data_args=data_args,
        # X_train_tensor=X_train_tensor,X_test_tensor=X_test_tensor,
        # y_train_tensor=y_train_tensor,y_test_tensor=y_test_tensor,
        # df_tr=df_tr,df_ts=df_ts,
        # scale_x=scale_x,scale_y=scale_y,y_scaler=y_scaler,
        # file_tr_key=file_tr_key,file_ts_key=file_ts_key,
        use_cpu=True, is_training=False,
        prediction_path=prediction_path,
        metrics_path=metrics_path,
        predict_train=predict_train
    )
    
    print("\n===== 预测流程完成 =====")
    return True

def load_and_predict(data_args, config, predict_train=False, device='cpu'):
    """加载模型并启动预测（入口函数）"""
    # 根据设备配置设置环境
    if device == 'cpu':
        # CPU配置
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 屏蔽GPU
        torch_device = torch.device('cpu')
    else:
        # GPU配置（检查可用性）
        if not torch.cuda.is_available():
            print("警告：GPU不可用，自动切换到CPU")
            torch_device = torch.device('cpu')
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        else:
            torch_device = torch.device('cuda')
            print(f"使用GPU设备: {torch.cuda.get_device_name(0)}")
    
    # 模式日志
    print(f"当前模式：加载模型预测（使用{torch_device}）")
    if not predict_train:
        print("应用模式：仅预测测试集，不计算训练集指标")
    
    # 从配置读取路径
    model_save_path = config['model_save_path']
    prediction_path = config['prediction_path']
    metrics_path = config['metrics_path']
    
    # 检查模型文件
    model_path = os.path.join(model_save_path, "best_MLP_model.pth")
    if not os.path.exists(model_path):
        print(f"错误：未找到模型文件 {model_path}")
        return False
    
    # 加载模型
    print(f"加载模型：{model_path}")
    checkpoint = torch.load(model_path, map_location=torch_device)
    model = MultiOutputNet(
        input_size=checkpoint['input_size'],
        output_size=checkpoint['output_size'],
        hidden_sizes=checkpoint['hidden_sizes'],
        dropout_rate=checkpoint['dropout_rate']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(torch_device)
    model.eval()  # 切换到评估模式
    
    # 执行预测
    print(f"使用设备: {torch_device} 进行预测")
    predict(
        model=model, device=torch_device, data_args=data_args,
        use_cpu=(torch_device.type == 'cpu'), is_training=False,
        prediction_path=prediction_path,
        metrics_path=metrics_path,
        predict_train=predict_train
    )
    
    print("\n===== 预测流程完成 =====")
    return True