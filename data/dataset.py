'''
数据处理模块：数据预处理、数据标准化，并可作为迭代器调用。

与 Loss、Model、optimizer 模块的联动：
    1. 本模块输出标准化后的特征矩阵 X（形状 (N, d)，不含偏置列）与标签 y（形状 (N, 1)）。
    2. 特征矩阵 X 可直接传入 model.Model 的 fit(X, y, loss_fn, optimizer)，
       Model 内部会自动拼接偏置列，Loss 内部基于含偏置的 X 计算损失与梯度。
    3. 训练逻辑回归示例：
           dp = DataProcessing()          # 读取 Social_Network_Ads.csv
           dp.process_data()              # 拆分 训练70% / 验证15% / 测试15%
           dp.standard_data()             # Z-score 标准化
           model = LogisticRegression(n_features=2)
           opt = Adam(lr=0.01)
           model.fit(dp.x_train, dp.y_train, CrossEntropy, opt)

    4. 迭代器：默认迭代训练集，可用 set_mode('train'/'val'/'test') 切换。
'''

import os

import numpy as np

__all__ = ['DataProcessing']


class DataProcessing:
    """数据处理类：负责数据读取、预处理（拆分）、标准化，并支持迭代器协议。"""

    def __init__(self, csv_path=None, feature_cols=None, label_col='Purchased'):
        # 数据来源：默认使用与脚本同目录的 Social_Network_Ads.csv
        if csv_path is None:
            csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    'Social_Network_Ads.csv')
        # 读取表头（列名）
        with open(csv_path, 'r', encoding='utf-8') as f:
            header = [h.strip() for h in f.readline().strip().split(',')]
        # 读取数值数据（跳过表头）
        data = np.loadtxt(csv_path, delimiter=',', skiprows=1)

        if label_col not in header:
            raise ValueError(f'标签列 {label_col} 不存在于数据中，可用列为 {header}')
        if feature_cols is None:
            feature_cols = [c for c in header if c != label_col]

        self.feature_cols = list(feature_cols)
        self.label_col = label_col

        label_idx = header.index(label_col)
        feature_idx = [header.index(c) for c in feature_cols]

        # 原始特征矩阵 (N, d) 与标签列向量 (N, 1)
        self.x = data[:, feature_idx].astype(np.float64)
        self.y = data[:, label_idx].astype(np.float64).reshape(-1, 1)

        # 拆分后的数据集（未拆分时，训练集 = 全部数据）
        self.x_train, self.y_train = self.x, self.y
        self.x_val = self.y_val = None
        self.x_test = self.y_test = None

        # 标准化参数（由训练集统计得到）
        self.mean = None
        self.std = None

        # 迭代器状态
        self.mode = 'train'
        self._iter_idx = 0

    # ===================== 迭代器协议 ===================== #

    def _get_current_data(self):
        """返回当前 mode 对应的 (X, y)。"""
        if self.mode == 'train':
            return self.x_train, self.y_train
        if self.mode == 'val':
            if self.x_val is None:
                raise ValueError('验证集尚未拆分，请先调用 process_data()')
            return self.x_val, self.y_val
        if self.mode == 'test':
            if self.x_test is None:
                raise ValueError('测试集尚未拆分，请先调用 process_data()')
            return self.x_test, self.y_test
        raise ValueError("mode 只能是 'train'、'val' 或 'test'")

    def set_mode(self, mode):
        """切换迭代器当前数据集（'train' / 'val' / 'test'），并重置游标。"""
        self.mode = mode
        self._iter_idx = 0
        return self

    def get_data(self, mode='train'):
        """直接获取指定数据集 (X, y)，便于传给 model.fit()。"""
        saved = self.mode
        self.mode = mode
        try:
            return self._get_current_data()
        finally:
            self.mode = saved

    def __len__(self):
        x, _ = self._get_current_data()
        return len(x)

    def __getitem__(self, item):
        """按索引/切片获取样本，返回 (特征, 标签)。"""
        x, y = self._get_current_data()
        return x[item], y[item]

    def __iter__(self):
        """返回自身作为迭代器，并重置游标。"""
        self._iter_idx = 0
        return self

    def __next__(self):
        """返回下一个样本 (xi, yi)，迭代结束抛出 StopIteration。"""
        x, y = self._get_current_data()
        if self._iter_idx >= len(x):
            raise StopIteration
        xi = x[self._iter_idx]
        yi = y[self._iter_idx]
        self._iter_idx += 1
        return xi, yi

    # ===================== 数据预处理 ===================== #

    def process_data(self, data=None, test_size=0.15, val_size=0.15,
                     shuffle=True, random_state=42):
        """数据预处理：将数据拆分为训练集(70%)、验证集(15%)、测试集(15%)。

        :param data: 可选，传入 (X, y) 元组以覆盖内置数据
        :param test_size: 测试集比例，默认 0.15
        :param val_size: 验证集比例，默认 0.15
        :param shuffle: 是否随机打乱，默认 True
        :param random_state: 随机种子
        :return: (x_train, x_val, x_test, y_train, y_val, y_test)
        """
        if data is not None:
            X, y = data
            self.x = np.asarray(X, dtype=np.float64)
            self.y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        n = len(self.y)
        indices = np.arange(n)
        if shuffle:
            rng = np.random.RandomState(random_state)
            rng.shuffle(indices)

        n_test = int(n * test_size)
        n_val = int(n * val_size)
        n_train = n - n_test - n_val

        test_idx = indices[:n_test]
        val_idx = indices[n_test:n_test + n_val]
        train_idx = indices[n_test + n_val:]

        self.x_train = self.x[train_idx]
        self.y_train = self.y[train_idx]
        self.x_val = self.x[val_idx]
        self.y_val = self.y[val_idx]
        self.x_test = self.x[test_idx]
        self.y_test = self.y[test_idx]

        self._iter_idx = 0
        return (self.x_train, self.x_val, self.x_test,
                self.y_train, self.y_val, self.y_test)

    # ===================== 数据标准化 ===================== #

    def standard_data(self, data=None, path=None):
        """Z-score 标准化：用训练集统计量，对训练/验证/测试集统一标准化。

        仅使用训练集的均值/标准差，避免数据泄漏；验证集与测试集复用同一组统计量。

        :param data: 可选，传入 (X, y) 元组以覆盖内置数据
        :param path: 可选，标准化参数 (mean/std) 的保存路径
        :return: (x_train_scaled, x_val_scaled, x_test_scaled)
        """
        if data is not None:
            X, y = data
            self.x = np.asarray(X, dtype=np.float64)
            self.y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
            # 覆盖数据后，训练集重置为全部数据
            self.x_train, self.y_train = self.x, self.y
            self.x_val = self.y_val = None
            self.x_test = self.y_test = None

        self.mean = self.x_train.mean(axis=0)
        self.std = self.x_train.std(axis=0)
        self.std[self.std == 0] = 1.0  # 防止标准差为 0 导致除零

        self.x_train = (self.x_train - self.mean) / self.std
        if self.x_val is not None:
            self.x_val = (self.x_val - self.mean) / self.std
        if self.x_test is not None:
            self.x_test = (self.x_test - self.mean) / self.std

        if path is not None:
            if not path.endswith('.npz'):
                path += '.npz'
            np.savez(path, mean=self.mean, std=self.std)

        return self.x_train, self.x_val, self.x_test

    def transform(self, X):
        """对新的原始数据应用已拟合的标准化参数（用于预测时预处理）。"""
        if self.mean is None:
            raise ValueError('请先调用 standard_data() 拟合标准化参数')
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean) / self.std
