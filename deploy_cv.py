# -*- coding: utf-8 -*-
"""----------------------------------------------------
Author: LEGIONYK
Project->file: Model_inference -> deploy_cv
IDE: PyCharm
Creation time: 2026/10/21 20:31
----------------------------------------------------"""
import os
import torch # 引入 torch，让它自动把 GPU 运行库加载进内存

# 强行把 PyTorch 自带的库路径加入环境变量（Windows 专属救星）
torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
os.environ["PATH"] = torch_lib_path + os.pathsep + os.environ["PATH"]


import sys
sys.stdout.reconfigure(encoding='utf-8')


import numpy as np
import onnxruntime as ort
from PIL import Image

# 1. 初始化端侧推理引擎 (指定优先使用 GPU)
# 如果在没有显卡的树莓派上，把 'CUDAExecutionProvider' 去掉即可，代码都不用改
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
session = ort.InferenceSession("resnet18.onnx", providers=providers)
print(f"✅ 当前使用的推理引擎: {session.get_providers()[0]}")

# 2. 端侧预处理 (非常关键：端侧没有 transforms，需要原生处理)
# 这里用一张纯色假图片代替
img = Image.fromarray(np.uint8(np.random.rand(224, 224, 3) * 255))
img_data = np.array(img).astype(np.float32) / 255.0  # 归一化
img_data = np.transpose(img_data, (2, 0, 1))         # HWC 转 CHW (3, 224, 224)
img_data = np.expand_dims(img_data, axis=0)          # 增加 Batch 维度 (1, 3, 224, 224)

# 3. 运行推理
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
outputs = session.run([output_name], {input_name: img_data})

# 4. 后处理 (取最大概率的类别)
predicted_class = np.argmax(outputs[0])
print(f"推理完成！预测的类别 ID 为: {predicted_class}")