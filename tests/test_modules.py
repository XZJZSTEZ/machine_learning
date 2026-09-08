'''核心模块单元测试：data / loss / optim / model。

用法：
    python -m unittest discover -s tests -v
'''

import os
import sys
import tempfile
import unittest

import numpy as np

# 将工程根目录（Engineering）加入 sys.path，确保能导入各子模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import DataProcessing
from loss.Loss import MSE, CrossEntropy
from model.Model import LinearRegression, LogisticRegression
from optim.optimizer import (
    SGD, BGD, Momentum, NAG, Adagrad, RMSprop, AdaDelta, Adam,
)


class TestDataProcessing(unittest.TestCase):
    """数据处理模块测试。"""

    def setUp(self):
        self.dp = DataProcessing()
        self.dp.process_data(random_state=42)
        self.dp.standard_data()

    def test_split_ratio(self):
        """拆分后各集合样本数之和等于总数，且比例约为 70/15/15。"""
        n = len(self.dp.x)
        self.assertEqual(len(self.dp.x_train) + len(self.dp.x_val) + len(self.dp.x_test), n)
        self.assertAlmostEqual(len(self.dp.x_train) / n, 0.70, delta=0.05)
        self.assertAlmostEqual(len(self.dp.x_val) / n, 0.15, delta=0.05)
        self.assertAlmostEqual(len(self.dp.x_test) / n, 0.15, delta=0.05)

    def test_standardization(self):
        """训练集标准化后均值≈0、标准差≈1。"""
        self.assertTrue(np.allclose(self.dp.x_train.mean(axis=0), 0, atol=1e-6))
        self.assertTrue(np.allclose(self.dp.x_train.std(axis=0), 1, atol=1e-6))

    def test_iterator(self):
        """迭代器能正确遍历训练集全部样本。"""
        self.dp.set_mode('train')
        count = 0
        for xi, yi in self.dp:
            self.assertEqual(len(xi), 2)
            count += 1
        self.assertEqual(count, len(self.dp.x_train))


class TestLoss(unittest.TestCase):
    """损失函数模块测试。"""

    def setUp(self):
        self.X = np.array([[1.0, 0.5, -1.0],
                           [1.0, 1.0, 2.0],
                           [1.0, -0.5, 0.3],
                           [1.0, 2.0, -1.5]])
        self.y_reg = np.array([[1.0], [2.0], [0.5], [1.5]])
        self.y_cls = np.array([[0.0], [1.0], [0.0], [1.0]])
        self.w = np.array([0.1, -0.2, 0.3])

    def test_mse_value_and_shape(self):
        loss = MSE(self.X, self.y_reg)
        self.assertIsInstance(loss.loss(self.w), float)
        self.assertEqual(loss.backward(self.w).shape, (3,))

    def test_crossentropy_value_and_shape(self):
        loss = CrossEntropy(self.X, self.y_cls)
        value = loss.loss(self.w)
        self.assertIsInstance(value, float)
        self.assertGreaterEqual(value, 0)
        self.assertEqual(loss.backward(self.w).shape, (3,))

    def test_mse_gradient(self):
        """用数值梯度（中心差分）验证解析梯度。"""
        self._check_gradient(MSE(self.X, self.y_reg))

    def test_crossentropy_gradient(self):
        self._check_gradient(CrossEntropy(self.X, self.y_cls))

    def _check_gradient(self, loss):
        eps = 1e-5
        grad = loss.backward(self.w)
        num_grad = np.zeros_like(self.w)
        for i in range(len(self.w)):
            wp = self.w.copy()
            wp[i] += eps
            wm = self.w.copy()
            wm[i] -= eps
            num_grad[i] = (loss.loss(wp) - loss.loss(wm)) / (2 * eps)
        self.assertTrue(np.allclose(grad, num_grad, atol=1e-4))


class TestOptimizers(unittest.TestCase):
    """优化器模块测试：八个优化器均能使损失下降。"""

    def setUp(self):
        self.X = np.array([[1.0, 0.5, -1.0],
                           [1.0, 1.0, 2.0],
                           [1.0, -0.5, 0.3],
                           [1.0, 2.0, -1.5],
                           [1.0, -1.0, 1.0],
                           [1.0, 0.0, 0.0]])
        self.y = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [0.0]])
        self.optimizers = {
            'SGD': SGD(lr=0.5),
            'BGD': BGD(lr=0.5),
            'Momentum': Momentum(lr=0.1, momentum=0.9),
            'NAG': NAG(lr=0.1, momentum=0.9),
            'Adagrad': Adagrad(lr=0.5),
            'RMSprop': RMSprop(lr=0.01),
            'AdaDelta': AdaDelta(rho=0.95),
            'Adam': Adam(lr=0.1),
        }

    def test_all_optimizers_decrease_loss(self):
        for name, opt in self.optimizers.items():
            model = LogisticRegression(n_features=2)
            loss_obj = CrossEntropy(self.X, self.y)
            initial = loss_obj.loss(model.get_params())
            for _ in range(500):
                opt.zero_grad(model)
                model.grad = loss_obj.backward(model.get_params())
                opt.step(model)
            final = loss_obj.loss(model.get_params())
            self.assertLess(final, initial,
                            f'{name} 未能降低损失: {initial:.4f} -> {final:.4f}')


class TestModel(unittest.TestCase):
    """模型模块测试。"""

    def test_logistic_predict_shape(self):
        X = np.array([[0.5, -1.0], [1.0, 2.0]])
        model = LogisticRegression(n_features=2)
        pred = model.predict(X)
        self.assertEqual(pred.shape, (2, 1))
        self.assertTrue(np.all((pred >= 0) & (pred <= 1)))

    def test_linear_regression_predict(self):
        model = LinearRegression(n_features=1)
        model.set_params([1.0, 2.0])  # y = 1 + 2x
        X = np.array([[1.0], [2.0], [3.0]])
        pred = model.predict(X).flatten()
        self.assertTrue(np.allclose(pred, [3.0, 5.0, 7.0]))

    def test_save_load_roundtrip(self):
        model = LogisticRegression(n_features=2)
        model.set_params([0.5, -0.3, 0.8])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = model.save(os.path.join(tmpdir, 'm.npz'))
            model2 = LogisticRegression(n_features=2)
            model2.load(path)
            self.assertTrue(np.allclose(model.get_params(), model2.get_params()))


if __name__ == '__main__':
    unittest.main()
