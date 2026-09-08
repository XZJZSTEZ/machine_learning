"""
模型函数模块：定义模型基类，以及线性回归、逻辑回归两种模型。

与 loss 模块（Loss.py）和 optimizer 模块（optimizer.py）的配合：
    1. 参数访问：get_params() / set_params()，供 optimizer.step() 读写权重。
    2. 梯度存储：self.grad 属性，供 optimizer.zero_grad() 清空、反向传播写入。
    3. 预测值：predict(X)，X 传原始特征（不含偏置列），内部自动拼接偏置。
    4. 参数持久化：save(path) / load(path)，用于保存/加载训练后的模型参数。
    5. fit() 训练：结合损失函数类与优化器实例完成完整训练闭环。

示例：
    model = LinearRegression(n_features=1)
    opt = Adam(lr=0.01)
    model.fit(X, y, MSE, opt, num_iterations=500)
    model.save('linear_model.npz')
    model.load('linear_model.npz')
"""

import numpy as np

__all__ = ['ModelBase', 'LinearRegression', 'LogisticRegression']


class ModelBase(object):
    """模型基类：负责参数管理、预测、参数保存/加载与训练。

    :param n_features: 特征数量（不含偏置项）
    :param bias: 是否包含偏置项，默认 True
    """

    def __init__(self, n_features, bias=True):
        self.n_features = int(n_features)
        self.bias = bool(bias)
        dim = self.n_features + (1 if self.bias else 0)
        self.w = np.zeros((dim, 1), dtype=np.float64)  # 权重（列向量）
        self.grad = None                                # 梯度，由反向传播写入

    # --------------------------- 参数管理 --------------------------- #

    def get_params(self):
        """获取模型参数（返回一维数组副本）。"""
        return self.w.flatten()

    def set_params(self, w):
        """设置模型参数。"""
        w = np.asarray(w, dtype=np.float64).reshape(-1, 1)
        if w.shape[0] != self.w.shape[0]:
            raise ValueError(f'权重维度应为 {self.w.shape[0]}，实际为 {w.shape[0]}')
        self.w = w

    # --------------------------- 预测相关 --------------------------- #

    def _add_bias(self, X):
        """对原始特征拼接偏置列，返回 (N, d+1) 矩阵。"""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.n_features:
            raise ValueError(f'特征维度应为 {self.n_features}，实际为 {X.shape[1]}')
        if self.bias:
            ones = np.ones((X.shape[0], 1))
            X = np.hstack([ones, X])
        return X

    def predict(self, X):
        """获取预测值（子类实现）。"""
        raise NotImplementedError

    # ------------------------- 参数保存与加载 ------------------------ #

    def save(self, path):
        """保存模型参数到 .npz 文件（同时记录特征维度与偏置信息）。"""
        if not path.endswith('.npz'):
            path += '.npz'
        np.savez(path, w=self.w, n_features=self.n_features, bias=self.bias)
        return path

    def load(self, path):
        """从 .npz 文件加载模型参数。"""
        if not path.endswith('.npz'):
            path += '.npz'
        data = np.load(path)
        self.set_params(data['w'])

    # ------------------------------ 训练 ---------------------------- #

    def fit(self, X, y, loss_fn, optimizer, num_iterations=100, verbose=True):
        """结合损失函数类与优化器实例训练模型，返回损失历史。

        :param X: 原始特征矩阵（不含偏置列），形状 (N, n_features)
        :param y: 标签列向量或一维数组
        :param loss_fn: 损失函数类（MSE 或 CrossEntropy），内部会自动实例化
        :param optimizer: 优化器实例（如 Adam(lr=0.001)）
        :param num_iterations: 迭代次数
        :param verbose: 是否打印训练进度
        """
        X_bias = self._add_bias(X)
        loss = loss_fn(X_bias, y)
        history = []
        for it in range(num_iterations):
            optimizer.zero_grad(self)                       # 清空上一轮梯度
            self.grad = loss.backward(self.get_params())     # 计算当前梯度
            optimizer.step(self)                             # 按算法更新参数
            loss_val = loss.loss(self.get_params())
            history.append(loss_val)
            if verbose and (it % 10 == 0 or it == num_iterations - 1):
                print(f'Iteration {it + 1}/{num_iterations}: loss = {loss_val:.6f}')
        return history


class LinearRegression(ModelBase):
    """线性回归模型：预测值 = X @ w（与 MSE 损失配合）。"""

    def predict(self, X):
        return self._add_bias(X) @ self.w


class LogisticRegression(ModelBase):
    """逻辑回归模型：预测值为 sigmoid 概率（与 CrossEntropy 损失配合）。"""

    def predict(self, X):
        z = self._add_bias(X) @ self.w
        return 1 / (1 + np.exp(-z))

    def predict_classes(self, X, threshold=0.5):
        """返回二分类标签（0/1）。"""
        return (self.predict(X) >= threshold).astype(int)
