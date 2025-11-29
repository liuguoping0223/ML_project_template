# ML Project Template

A machine learning project template for training and prediction tasks.

## 运行流程 (Running Process)

1. 在`config.yaml`里进行配置，例如文件路径，模型超参数等。
   Configure settings in `config.yaml`, such as file paths and model hyperparameters.

2. 执行`train.py`来进行训练：
   Run `train.py` to start training:
   ```bash
   python train.py
   ```
   训练后会保存最佳迭代次数对应的模型，并生成预测结果。
   The best model will be saved after training, along with prediction results.

3. 如果已经有了训练好的模型，那么预测就无需再次训练。执行`predict.py`来加载模型进行预测：
   If you already have a trained model, you can skip training and run `predict.py` to load the model for prediction:
   ```bash
   python predict.py
   ```

## 文件夹说明 (Directory Structure)

### `data`文件夹
存放数据集文件，以及模型预测的数据文件。
Data set files and model prediction result files.

### `models`文件夹
存放训练后保存的最佳模型；损失曲线；模型超参数配置，等等。
Best trained models, loss curves, model hyperparameter configurations, etc.

### `src`文件夹
存放源代码。
Source code files.

### `logs`和`outputs`文件夹
尚未用到。
Currently unused.

## 技术栈 (Tech Stack)
- Python 3.x
- PyTorch
- Pandas
- Scikit-learn
- NumPy

**Author: Guo-Ping Liu**  
**Date: 2025/8/5**