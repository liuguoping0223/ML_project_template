# -*- coding: utf-8 -*-

# predict.py
import argparse
import yaml
from src.data_loader import load_data
#from src.predictor import load_and_predict
import src.predictor

def main1():
    # # 基础命令行参数
    # parser = argparse.ArgumentParser(description='加载模型预测')
    # parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='cpu',
    #                    help='指定设备（注：当前版本强制使用CPU）')
    # args = parser.parse_args()  # 补充解析步骤
    
    # # 明确提示设备状态
    # print(f"警告：当前预测版本强制使用CPU，忽略--device={args.device}参数")
    
    # 加载配置
    try:
        with open('config.yaml', 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 检查必要配置项
        if 'prediction' not in config or 'predict_train' not in config['prediction']:
            raise KeyError("配置文件缺少必要项：prediction.predict_train")
    except Exception as e:
        print(f"配置文件加载失败：{str(e)}")
        return
    
    # 加载数据
    print("\n===== 加载数据 =====")
    try:
        data_args = load_data(config)
    except Exception as e:
        print(f"数据加载失败：{str(e)}")
        return
    
    # 启动预测
    print("\n===== 开始预测（设备: 单个CPU核心） =====")
    src.predictor.load_and_predict_cpu(data_args, config, predict_train=config['prediction']['predict_train'])

def main():
    # 基础命令行参数（可选，用于临时覆盖配置文件）
    parser = argparse.ArgumentParser(description='加载模型预测')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default=None,
                       help='指定设备（可选，优先于配置文件）')
    args = parser.parse_args()
    
    # 加载配置
    try:
        with open('config.yaml', 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 检查必要配置项
        required_pred_keys = ['predict_train', 'device']
        if 'prediction' not in config:
            raise KeyError("配置文件缺少必要项：prediction")
        for key in required_pred_keys:
            if key not in config['prediction']:
                raise KeyError(f"配置文件缺少必要项：prediction.{key}")
                
        # 确定设备：命令行参数优先于配置文件
        device = args.device if args.device is not None else config['prediction']['device']
        
    except Exception as e:
        print(f"配置文件加载失败：{str(e)}")
        return
    
    # 加载数据
    print("\n===== 加载数据 =====")
    try:
        data_args = load_data(config)
    except Exception as e:
        print(f"数据加载失败：{str(e)}")
        return
    
    # 启动预测（传入设备参数）
    print(f"\n===== 开始预测（配置设备: {device}） =====")
    src.predictor.load_and_predict(data_args, config, predict_train=\
                     config['prediction']['predict_train'], device=device)


if __name__ == "__main__":
    main()
