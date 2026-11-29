import onnxruntime as ort
from typing import Optional, Tuple, List, Dict, Union, Any
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
def show(img, title='Image', is_destroy=False):
    """显示图像"""
    if img is None or img.size == 0:
        print(f"无法显示图像: {title}")
        return

    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 400, 400)
    cv2.imshow(title, img)
    cv2.waitKey(0)
    if is_destroy: cv2.destroyAllWindows()

class AIInferenceBase:
    """
    AI推理基类（支持分类/检测/分割/关键点等任务的公共流程）
    任务类型: classification/detection/segmentation/keypoint
    """

    def __init__(
            self,
            model_path: str,
            task_type: str = "detection",
            input_size: Tuple[int, int] = (640, 640),  # (H, W)
            use_gpu: bool = False,
            yolo_type: str = "yolov8",
            **kwargs
    ):
        """
        :param task_type: 任务类型
        :param input_size: 模型输入尺寸 (高度, 宽度)
        :param use_gpu: 是否使用GPU推理
        :param kwargs: 任务特定参数（如类别名称、置信度阈值等）
        """
        self.task_type = task_type
        self.input_size = input_size
        self.use_gpu = use_gpu
        self.class_names = kwargs.get("class_names", [])
        self.yolo_type = yolo_type

        # ONNX Runtime初始化
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        # 会话周期。ort类的基础对象
        # 加载onnx模型结构到内存中。模型只需要加载1次。
        self.session = ort.InferenceSession(model_path, providers=providers)

        # 必须，动态去获取，输入或者输出节点的名称
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

        print(f"✅ 初始化成功 | 任务: {task_type} | 设备: {'GPU' if use_gpu else 'CPU'} | 输入尺寸: {input_size}")

    # ------------------------- 预处理方法 -------------------------
    def preprocess_resize(self, image: np.ndarray) -> np.ndarray:
        """调整图像尺寸"""
        raise NotImplementedError("子类需实现resize逻辑")

    def preprocess_normalize(self, image: np.ndarray) -> np.ndarray:
        """归一化图像"""
        raise NotImplementedError("子类需实现归一化逻辑")

    def preprocess_to_tensor(self, image: np.ndarray) -> np.ndarray:
        """转换为NCHW张量"""

        return np.transpose(image, (2, 0, 1))[np.newaxis, ...]

    def run_preprocess(self, image: np.ndarray) -> np.ndarray:
        """完整预处理流水线 pipline"""
        image = self.preprocess_resize(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.preprocess_normalize(image)
        return self.preprocess_to_tensor(image)

    # ------------------------- 核心推理 -------------------------
    def forward(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        """执行模型推理"""
        # 从onnx 中去找输入和输出节点的名称。固定的
        return self.session.run(self.output_names, {self.input_name: input_tensor})

    # ------------------------- 后处理方法 -------------------------
    def postprocess_classification(self, outputs: List[np.ndarray]) -> Dict[str, Any]:
        """分类后处理"""
        raise NotImplementedError

    def postprocess_detection(self, outputs: List[np.ndarray]) -> List[Dict[str, Any]]:
        """检测后处理"""
        raise NotImplementedError

    def postprocess_yolo_segmentation(self, outputs: List[np.ndarray]) -> np.ndarray:
        """分割后处理（统一接口）"""
        raise NotImplementedError

    def postprocess_mask_segmentation(self, outputs: List[np.ndarray]) -> np.ndarray:
        """分割后处理（统一接口）"""
        raise NotImplementedError

    def postprocess_keypoint(self, outputs: List[np.ndarray]) -> Dict[str, Any]:
        """关键点后处理"""
        raise NotImplementedError

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """Softmax函数"""
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    # ------------------------- 统一接口 -------------------------
    def predict(self, image: np.ndarray) -> Any:
        """通用预测接口"""
        tensor = self.run_preprocess(image)
        tensor = tensor.astype(np.float32)
        outputs = self.forward(tensor)

        if self.task_type == "classification":
            return self.postprocess_classification(outputs)
        elif self.task_type == "detection":
            return self.postprocess_detection(outputs)
        elif self.task_type == "yolo-segmentation":
            return self.postprocess_yolo_segmentation(outputs)
        elif self.task_type == "mask-segmentation":
            return self.postprocess_mask_segmentation(outputs)
        elif self.task_type == "keypoint":
            return self.postprocess_keypoint(outputs)
        raise ValueError(f"未知任务类型: {self.task_type}")


class ImageClassifier(AIInferenceBase):
    """图像分类任务实现"""

    def __init__(self, model_path: str, class_names: Optional[List[str]] = None, use_gpu: bool = False):
        super().__init__(
            model_path=model_path,
            task_type="classification",
            input_size=(224, 224),
            use_gpu=use_gpu,
            class_names=class_names or []
        )

    def preprocess_resize(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, (self.input_size[1], self.input_size[0]))

    def preprocess_normalize(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        return (image - mean) / std

    def postprocess_classification(self, outputs: List[np.ndarray]) -> Dict[str, Any]:
        prob = self.softmax(outputs[0])[0]
        class_id = np.argmax(prob)
        return {
            "class": self.class_names[class_id] if self.class_names else str(class_id),
            "confidence": float(prob[class_id]),
            "all_probs": prob.tolist() if len(self.class_names) == len(prob) else None
        }

if __name__ == "__main__":
    img_path = "../bus.jpg"
    image = cv2.imread(img_path)
    model_path = r"../resnet18.onnx"
    cls = ImageClassifier(model_path)
    result = cls.predict(image)
    print(result)



