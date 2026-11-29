# 1. 使用官方带有 CUDA 11.8 的 Ubuntu 基础镜像
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 2. 设置时区和语言环境
ENV TZ=Asia/Shanghai
ENV LANG=C.UTF-8
RUN ln -snf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime && echo "Asia/Shanghai" > /etc/timezone

# 3. 安装 Python 3.10、pip 和 OpenCV 需要的系统底层库
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 4. 设置容器内的工作目录
WORKDIR /app

# 5. 直接使用国内镜像源安装依赖（完美避开你之前踩过的坑）
RUN pip3 install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    numpy==1.26.4 \
    opencv-python==4.11.0.86 \
    onnx==1.16.3 \
    onnxruntime-gpu==1.16.3 \
    pillow

# 6. 单独指定 PyTorch 的 CUDA 11.8 下载源（确保装对 GPU 版本）
RUN pip3 install --no-cache-dir torch==2.2.2+cu118 torchvision==0.17.2+cu118 torchaudio==2.2.2+cu118 -f https://mirror.sjtu.edu.cn/pytorch-wheels/cu118/

# 7. 把当前目录下的所有文件（代码、图片、模型）复制进容器
COPY . .

# 8. 容器启动时默认执行你的脚本
CMD ["python3", "deploy_yolo.py"]