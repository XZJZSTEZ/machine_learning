"""
损失函数模块：提供损失函数基类，以及 MSE（均方误差）和 CrossEntropy（交叉熵）两种损失函数。

约定：
    1. 特征矩阵 X 需已包含偏置列（即 X 的形状为 (N, d+1)），标签 y 为列向量 (N, 1)。
    2. 每个损失函数类提供两个核心方法：
       - loss(w)：计算损失函数值（标量）
       - gradient(w)：计算损失函数对权重 w 的梯度（返回一维数组）
    3. 权重 w 既支持一维数组 (d+1,)，也支持列向量 (d+1, 1)，内部会统一 reshape。

与 optimizer.py 的配合示例：
    loss = MSE(X_bias, y)
    grad = loss.gradient(model.get_params())   # 得到一维梯度，可写入 model.grad
    model.grad = grad
    opt.step(model)
"""

import numpy as np

__all__ = ['LossBase', 'MSE', 'CrossEntropy']


class LossBase(object):
    """损失函数基类：存储特征与标签，定义损失值与梯度的统一接口。"""

    def __init__(self, X, y):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        if self.X.ndim != 2:
            raise ValueError('特征矩阵 X 必须是二维数组，形状为 (N, d+1)')
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError(f'X 与 y 样本数不一致：X 有 {self.X.shape[0]} 行，y 有 {self.y.shape[0]} 行')

    @staticmethod
    def _reshape_w(w, n_features):
        """将权重统一为列向量，并校验维度。"""
        w = np.asarray(w, dtype=np.float64).reshape(-1, 1)
        if w.shape[0] != n_features:
            raise ValueError(f'权重维度应为 {n_features}，实际为 {w.shape[0]}')
        return w

    def loss(self, w):
        """计算损失函数值（子类实现）。"""
        raise NotImplementedError

    def backward(self, w):
        """计算损失函数梯度（子类实现）。"""
        raise NotImplementedError

    def __call__(self, w):
        """允许直接以 loss(w) 的方式调用计算损失值。"""
        return self.loss(w)


class MSE(LossBase):
    """均方误差损失，用于线性回归。

    L(w) = mean((y - X w)^2)
    dL/dw = -2 X^T (y - X w) / N
    """

    def loss(self, w):
        w = self._reshape_w(w, self.X.shape[1])
        residual = self.y - self.X @ w
        return float(np.mean(residual ** 2))

    def backward(self, w):
        w = self._reshape_w(w, self.X.shape[1])
        N = self.X.shape[0]
        residual = self.y - self.X @ w
        return (-2 * self.X.T @ residual / N).flatten()


class CrossEntropy(LossBase):
    """交叉熵损失，用于二分类逻辑回归（标签 y 取 0 或 1）。

    L(w) = -mean(y * log(p) + (1 - y) * log(1 - p))，其中 p = sigmoid(X w)
    dL/dw = X^T (p - y) / N
    """

    def loss(self, w):
        w = self._reshape_w(w, self.X.shape[1])
        z = self.X @ w
        p = 1 / (1 + np.exp(-z))
        eps = 1e-15
        p = np.clip(p, eps, 1 - eps)
        return float(-np.mean(self.y * np.log(p) + (1 - self.y) * np.log(1 - p)))

    def backward(self, w):
        w = self._reshape_w(w, self.X.shape[1])
        N = self.X.shape[0]
        z = self.X @ w
        p = 1 / (1 + np.exp(-z))
        return (self.X.T @ (p - self.y) / N).flatten()


# from loss.Loss import MSE, CrossEntropy
# from loss.optimizer import Adam
#
# # X_bias 已含偏置列，y 为标签
# loss = MSE(X_bias, y)
#
# opt = Adam(lr=0.001)
# for _ in range(epochs):
#     opt.zero_grad(model)  # 清空上一轮梯度
#     model.grad = loss.gradient(model.get_params())  # 计算梯度写入 model
#     opt.step(model)  # 按算法更新权重
