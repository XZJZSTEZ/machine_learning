from flask import Flask, request, jsonify
import os
from datetime import datetime
import uuid
from sange.ALLDetect import ImageClassifier
import numpy as np
import torch,cv2

app = Flask(__name__)

# 配置文件上传的临时目录
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
"""
如果接受file，需要request.form
如果是普通的接受参数，需要为request.get_json()
"""
model_path = r"mobilenet_v2_3class.onnx"    #模型加载，只需要1次全局
myModel = ImageClassifier(model_path)

@app.route('/ai/detect', methods=['POST'])
def detect():
    """
    图片检测接口
    请求参数：
        file: 图片文件
        ext: 文件后缀名
        conf: 置信度阈值
        Classes: 类别
    """
    try:
        # 1. 获取请求参数
        file = request.files.get('file') # 传过来是一个二进制

        ext = request.form.get('ext', 'jpg')
        print(request.form)


        if not file:
            return jsonify({
                "tasktype": "detect",
                "datatime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "classid": "",
                "score": "0",
                "error": "未找到文件"
            }), 400

        # 2. 将二进制接受到的流转成PILLOW对象
        file_bytes = np.frombuffer(file.read(), np.uint8)   #二进制字符串
        # 3. 使用 OpenCV 解码图片
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)   # 二进制文件转numpy,调预测函数。
        # 2. 保存文件（可选）                                   # OSS桶，就是存储云盘，存好的文件
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        result = myModel.predict(image) # 是 一个tensor，把结果下载到cpu中，再转字符串或者int,float

        # 4. 返回检测结果
        response_data = {
            "tasktype": "classify",
            "datatime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "result": result,

        }

        return jsonify(response_data)

    except Exception as e:
        return jsonify({
            "tasktype": "detect",
            "datatime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "result": None,
            "error": str(e)
        }), 500


@app.route('/', methods=['GET'])
def index():
    return "AI Detection Service is Running!"


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")
    print("server start,success")