"""
优化器模块：实现八个梯度下降算法。

模型（model）接口约定（由 model.Model 模块统一提供，本模块直接依赖）：
    1. model.get_params() -> 一维 numpy 数组：读取模型参数
    2. model.set_params(params) -> None：写回模型参数
    3. model.grad：存储模型梯度（反向传播写入，zero_grad 将其清空为 None）

职责划分：参数/梯度的读取与存储由模型负责；本模块只负责
“拿到梯度后如何更新参数”的算法逻辑，以及 weight_decay 正则与梯度清零语义。

各优化器超参数均可在构造时手动调节，例如：
    SGD(lr=0.1, weight_decay=0.01)
    Momentum(lr=0.1, momentum=0.9, weight_decay=0.01)
    Adam(lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8)
"""

import numpy as np

__all__ = [
    'OptimizerBase', 'SGD', 'BGD', 'Momentum', 'NAG',
    'Adagrad', 'RMSprop', 'AdaDelta', 'Adam',
]


class OptimizerBase(object):
    """优化器基类：处理 weight_decay 正则与梯度清零，供子类实现具体更新算法。"""

    def __init__(self, lr=0.01, weight_decay=0.0):
        self.lr = lr
        self.weight_decay = weight_decay

    def zero_grad(self, model):
        """清空模型梯度（将上一轮梯度置空，避免累积）。"""
        model.grad = None

    def _get_grad(self, model, params=None):
        """读取模型梯度（一维数组），并叠加 weight_decay 正则项。"""
        grad = model.grad
        if grad is None:
            raise ValueError('模型梯度为空，请先完成前向/反向传播并将梯度写入 model.grad')
        grad = np.asarray(grad, dtype=np.float64).reshape(-1)
        if self.weight_decay:
            params = model.get_params() if params is None else params
            grad = grad + self.weight_decay * params
        return grad

    def step(self, model):
        """更新模型参数（由子类实现具体算法）。"""
        raise NotImplementedError


class SGD(OptimizerBase):
    """随机梯度下降：每次使用单样本（或随机小批量）梯度直接更新参数。"""

    def __init__(self, lr=0.01, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        model.set_params(params - self.lr * grad)


class BGD(OptimizerBase):
    """批量梯度下降：使用全量样本梯度更新参数。

    说明：BGD 与 SGD 的 step 更新公式相同（w -= lr * grad），
    区别在于调用时 model.grad 是由全量数据计算得到。
    """

    def __init__(self, lr=0.01, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        model.set_params(params - self.lr * grad)


class Momentum(OptimizerBase):
    """动量梯度下降：引入历史梯度的指数滑动平均（速度 v）加速收敛。"""

    def __init__(self, lr=0.01, momentum=0.9, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)
        self.momentum = momentum
        self.v = None  # 速度（历史梯度动量）

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        if self.v is None or self.v.shape != params.shape:
            self.v = np.zeros_like(params)
        # v = momentum * v - lr * grad
        self.v = self.momentum * self.v - self.lr * grad
        model.set_params(params + self.v)


class NAG(OptimizerBase):
    """Nesterov 加速梯度：在动量更新前先沿历史方向“前瞻”一步再计算梯度。"""

    def __init__(self, lr=0.01, momentum=0.9, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)
        self.momentum = momentum
        self.v = None

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        if self.v is None or self.v.shape != params.shape:
            self.v = np.zeros_like(params)
        v_prev = self.v.copy()
        self.v = self.momentum * self.v - self.lr * grad
        # NAG 前瞻更新：w = w - momentum * v_prev + (1 + momentum) * v
        w_new = params - self.momentum * v_prev + (1 + self.momentum) * self.v
        model.set_params(w_new)


class Adagrad(OptimizerBase):
    """自适应梯度：累积梯度平方和，为不同参数自动调整学习率（稀疏特征友好）。"""

    def __init__(self, lr=0.01, eps=1e-8, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)
        self.eps = eps
        self.G = None  # 梯度平方累积和

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        if self.G is None or self.G.shape != params.shape:
            self.G = np.zeros_like(params)
        self.G += grad ** 2
        model.set_params(params - self.lr * grad / (np.sqrt(self.G) + self.eps))


class RMSprop(OptimizerBase):
    """RMSprop：用指数滑动平均（而非全量累加）估计梯度二阶矩，缓解 Adagrad 学习率衰减过快问题。"""

    def __init__(self, lr=0.001, decay=0.9, eps=1e-8, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)
        self.decay = decay
        self.eps = eps
        self.cache = None  # E[g^2]

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        if self.cache is None or self.cache.shape != params.shape:
            self.cache = np.zeros_like(params)
        self.cache = self.decay * self.cache + (1 - self.decay) * grad ** 2
        model.set_params(params - self.lr * grad / (np.sqrt(self.cache) + self.eps))


class AdaDelta(OptimizerBase):
    """AdaDelta：无需手动设置学习率，用参数更新量 delta 的滑动平均自适应调整步长。"""

    def __init__(self, rho=0.95, eps=1e-6, weight_decay=0.0):
        super().__init__(lr=None, weight_decay=weight_decay)
        self.rho = rho
        self.eps = eps
        self.cache = None       # E[g^2]
        self.delta_cache = None  # E[delta^2]

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        if self.cache is None or self.cache.shape != params.shape:
            self.cache = np.zeros_like(params)
            self.delta_cache = np.zeros_like(params)
        self.cache = self.rho * self.cache + (1 - self.rho) * grad ** 2
        delta = -np.sqrt(self.delta_cache + self.eps) / np.sqrt(self.cache + self.eps) * grad
        self.delta_cache = self.rho * self.delta_cache + (1 - self.rho) * delta ** 2
        model.set_params(params + delta)


class Adam(OptimizerBase):
    """Adam：结合动量（一阶矩）与 RMSprop（二阶矩），并做偏差校正。"""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        super().__init__(lr=lr, weight_decay=weight_decay)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None  # 一阶矩
        self.v = None  # 二阶矩
        self.t = 0     # 时间步

    def step(self, model):
        params = model.get_params()
        grad = self._get_grad(model, params)
        if self.m is None or self.m.shape != params.shape:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        # 偏差校正
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        model.set_params(params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps))
