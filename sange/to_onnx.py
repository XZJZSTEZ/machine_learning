import torch
import torch.onnx


# 假设您的模型是 CNN，输入为 1x32x32，输出为 1x10
def export_model_to_onnx(model, onnx_path='model.onnx'):
    """
    将 PyTorch 模型导出为 ONNX 格式

    Args:
        model: PyTorch 模型
        onnx_path: ONNX 文件保存路径
    """
    model.eval()  # 设置为评估模式

    # 1. 确定模型的输入尺寸
    dummy_input = torch.randn(1, 1, 32, 32)

    # 导出 ONNX
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=['input'], # 2. 需要设置onnx的输入节点和输出节点的名称，一般固定。
        output_names=['output'],
        opset_version=11, # 3. onnx算子的版本。最新到19。推荐11/12
        do_constant_folding=True,
        dynamic_axes=None  #
    )

    print(f"模型已成功导出到: {onnx_path}")

    # 4. 测试，能否加载成功。
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX 模型验证通过")
    except ImportError:
        print("请安装 onnx 包以验证模型: pip install onnx")


# 使用示例
if __name__ == "__main__":
    # 因为 model.pth，只有权重
    from day4 import MyModel
    model = MyModel() # 5. 加载模型的结构
    # 6. 把权重赋到model这个结构中
    model.load_state_dict(torch.load('mobilenet_v2-b0353104.pth'))
    export_model_to_onnx(model)



