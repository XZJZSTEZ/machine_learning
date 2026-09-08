'''对比脚本：八个优化器在同一数据集上训练，绘制损失收敛对比图。

用法：
    cd Engineering
    python compare_optimizers.py

结果保存到 runs/optimizer_comparison.png
'''

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# 将工程根目录加入 sys.path，确保能导入各子模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import DataProcessing
from loss.Loss import CrossEntropy
from model.Model import LogisticRegression
from optim.optimizer import (
    SGD, BGD, Momentum, NAG, Adagrad, RMSprop, AdaDelta, Adam,
)

plt.rcParams['font.sans-serif'] = ['Source Han Sans SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def main():
    num_iterations = 500

    # 1. 加载并预处理数据（八个优化器共用同一份数据）
    dataset = DataProcessing()
    dataset.process_data()
    dataset.standard_data()
    X_train, y_train = dataset.x_train, dataset.y_train
    X_bias = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    n_features = len(dataset.feature_cols)
    print(f'数据规模: 训练集 {len(X_train)} 条, 特征数 {n_features}\n')

    # 2. 定义八个优化器（各算法常用超参数，可自行调整）
    optimizers = {
        'SGD': SGD(lr=0.5),
        'BGD': BGD(lr=0.5),
        'Momentum': Momentum(lr=0.1, momentum=0.9),
        'NAG': NAG(lr=0.1, momentum=0.9),
        'Adagrad': Adagrad(lr=0.5),
        'RMSprop': RMSprop(lr=0.01),
        'AdaDelta': AdaDelta(rho=0.95),
        'Adam': Adam(lr=0.1),
    }

    # 3. 逐个训练并记录损失历史
    histories = {}
    for name, optimizer in optimizers.items():
        model = LogisticRegression(n_features=n_features)   # 每个优化器从相同的零权重开始
        loss_obj = CrossEntropy(X_bias, y_train)
        # history[0] = 初始损失（step 之前，零权重时为 ln2 ≈ 0.693）
        history = [loss_obj.loss(model.get_params())]
        for it in range(num_iterations):
            optimizer.zero_grad(model)
            model.grad = loss_obj.backward(model.get_params())
            optimizer.step(model)
            history.append(loss_obj.loss(model.get_params()))
        histories[name] = history
        print(f'{name:<10} 初始 loss={history[0]:.4f}  最终 loss={history[-1]:.4f}')

    # 4. 绘制收敛对比图
    plt.figure(figsize=(12, 8))
    for name, history in histories.items():
        plt.plot(range(num_iterations + 1), history, linewidth=2, label=name)
    plt.xlabel('迭代次数', labelpad=5, loc='right')
    plt.ylabel('损失函数值', labelpad=5, loc='top')
    plt.title('八个优化器收敛对比（逻辑回归 / CrossEntropy）')
    plt.legend(loc='upper right', ncol=2)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, 'optimizer_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'\n对比图已保存: {path}')


if __name__ == '__main__':
    main()
