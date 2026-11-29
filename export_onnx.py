# -*- coding: utf-8 -*-
"""----------------------------------------------------
Author: LEGIONYK
Project->file: Model_inference -> export_onnx
IDE: PyCharm
Creation time: 2026/10/21 20:23
----------------------------------------------------"""
import torch
import torchvision.models as models


# 1. 加载 PyTorch 预训练模型（第一次跑会自动下载 44MB 权重）
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval() # 开启推理模式

# 2. 造一个假数据 (Batch, Channel, Height, Width)
# 注意：端侧模型输入通常是固定的，这里固定为 1x3x224x224
dummy_input = torch.randn(1, 3, 224, 224)

# 3. 导出为 ONNX
torch.onnx.export(
    model,
    dummy_input,
    "resnet18.onnx",         # 导出的路径
    export_params=True,
    opset_version=12,           # ONNX 版本
    input_names=['input'],      # 给输入起个名字
    output_names=['output'],    # 给输出起个名字
    dynamic_axes={'input': {0: 'batch_size'}} # 允许动态 batch
)
print("✅ 导出成功！生成文件：resnet18.onnx")