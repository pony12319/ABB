
# 六轴机械臂角度预测项目

本项目基于 ResNet18 卷积神经网络，实现对机械臂视频帧的六轴角度预测。训练数据为视频帧与对应的六轴角度 Excel 文件，模型训练后可对新视频帧进行角度预测。

## 项目结构

```
present/
├── ABB2025CUP_Pre_20250319_5Cycle_Angle1_Template.xlsx  # 六轴角度数据预测结果
├── requirements.txt                                     # 项目依赖
├── data/                                                # 数据集文件夹（存放视频帧、Excel等已略）
├── models/
│   ├── cnn_regressor_epoch50.pth                        # 已训练模型权重
│   ├── cnn_regressor_se.py                              # 模型定义脚本
│   
├── scripts/
│   ├── predict_with_smoothing.py                        # 预测与平滑脚本
│   ├── train_model.py                                   # 训练脚本
├── utils/
│   ├── dataset.py                                       # 数据集的加载、预处理等
```

## 环境依赖

请先安装依赖：

```bash
pip install -r requirements.txt
```


## 使用方法

### 1. 训练模型

将训练数据（视频帧与对应 Excel 文件）放入 `data/` 文件夹，运行：

```bash
python scripts/train_model.py
```

训练完成后，模型权重将保存在 `models/cnn_regressor_epoch50.pth`。

### 2. 预测角度

将待预测视频帧放入 `data/` 文件夹，运行：

```bash
python scripts/predict_with_smoothing.py
```

预测结果将输出或保存到指定文件。

## 主要文件说明

- `models/cnn_regressor_se.py`：ResNet18 回归模型定义。
- `scripts/train_model.py`：模型训练主脚本。
- `scripts/predict_with_smoothing.py`：模型预测及结果平滑处理脚本。
- `ABB2025CUP_Pre_20250319_5Cycle_Angle1_Template.xlsx`：六轴角度数据预测结果。

