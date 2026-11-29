# -*- coding: utf-8 -*-
"""----------------------------------------------------
Author: LEGIONYK
Project->file: Model_inference -> deploy_yolo
IDE: PyCharm
Creation time: 2026/10/21 21:08
----------------------------------------------------"""
import os
import torch
import sys

sys.stdout.reconfigure(encoding='utf-8')

# 借用 PyTorch 的 CUDA 库给 ONNX 用（老配方）
torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
os.environ["PATH"] = torch_lib_path + os.pathsep + os.environ["PATH"]

import cv2
import numpy as np
import onnxruntime as ort

# 1. 加载端侧模型
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
session = ort.InferenceSession("yolov8n.onnx", providers=providers)
print(f"✅ 目标检测引擎: {session.get_providers()[0]}")

# 2. 读取真实图片并预处理
image_path = "bus.jpg"
original_img = cv2.imread(image_path)
h, w = original_img.shape[:2]

img = cv2.resize(original_img, (640, 640))
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_norm = img_rgb.astype(np.float32) / 255.0
img_chw = np.transpose(img_norm, (2, 0, 1))
img_input = np.expand_dims(img_chw, axis=0)

# 3. GPU 推理
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: img_input})

# 4. 后处理
outputs = np.squeeze(outputs[0]).T
boxes = []
confidences = []
class_ids = []

for row in outputs:
    scores = row[4:]
    class_id = np.argmax(scores)
    confidence = scores[class_id]

    if confidence > 0.5:
        x, y, w_box, h_box = row[0], row[1], row[2], row[3]
        x1 = int((x - w_box / 2) * w / 640)  # 缩放回原图尺寸
        y1 = int((y - h_box / 2) * h / 640)
        w_scaled = int(w_box * w / 640)
        h_scaled = int(h_box * h / 640)

        boxes.append([x1, y1, w_scaled, h_scaled])
        confidences.append(float(confidence))
        class_ids.append(class_id)

indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.5, nms_threshold=0.4)

# 5. 画框并保存
print(f"推理完成！发现了 {len(indices)} 个目标。")
for i in indices:
    x, y, w_box, h_box = boxes[i]
    cv2.rectangle(original_img, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
    label = f"Class: {class_ids[i]}, Conf: {confidences[i]:.2f}"
    cv2.putText(original_img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

cv2.imwrite("result.jpg", original_img)
print("✅ 结果已保存为 result.jpg，请去当前文件夹查看！")