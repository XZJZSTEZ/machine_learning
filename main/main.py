'''main 主函数：串起数据加载、模型训练、保存、测试与结果可视化全流程。

说明：
    1. 不使用 torch，完全基于 numpy + 本工程自研模块实现。
    2. 训练循环采用 PyTorch 风格：zero_grad -> forward -> backward -> step。
    3. 涉及模块：data / loss / optim / model / Tool。
'''

import os
import sys
import json

import numpy as np

# 将工程根目录（Engineering）加入 sys.path，确保能导入各子模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import DataProcessing
from loss.Loss import CrossEntropy
from optim.optimizer import Adam
from model.Model import LogisticRegression
from Tool.datapostprocessing import DataPostProcessing


def main():
    """串起数据加载、模型训练、保存、测试与结果可视化全流程。"""

    # ===================== 训练配置 ===================== #
    config = {
        'model': 'LogisticRegression',
        'loss': 'CrossEntropy',
        'optimizer': 'Adam',
        'learning_rate': 0.1,
        'num_iterations': 1000,
        'threshold': 0.5,
        'test_size': 0.15,
        'val_size': 0.15,
        'random_state': 42,
    }
    runs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')
    os.makedirs(runs_dir, exist_ok=True)

    # ===== 1. 加载并预处理数据 ===== #
    print('===== 1. 加载并预处理数据 =====')
    dataset = DataProcessing()
    dataset.process_data(test_size=config['test_size'],
                         val_size=config['val_size'],
                         random_state=config['random_state'])
    dataset.standard_data()
    print(f'特征: {dataset.feature_cols}, 标签: {dataset.label_col}')
    print(f'训练集 {len(dataset.x_train)} / 验证集 {len(dataset.x_val)} / 测试集 {len(dataset.x_test)}')

    # ===== 2. 创建模型与优化器 ===== #
    print('\n===== 2. 创建模型与优化器 =====')
    model = LogisticRegression(n_features=len(dataset.feature_cols))
    optimizer = Adam(lr=config['learning_rate'])
    print(f'模型: {config["model"]}, 优化器: {config["optimizer"]}(lr={config["learning_rate"]})')

    # ===== 3. 训练模型（PyTorch 风格循环） ===== #
    print('\n===== 3. 训练模型 =====')
    X_train, y_train = dataset.x_train, dataset.y_train
    X_bias = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    loss_obj = CrossEntropy(X_bias, y_train)
    num_iterations = config['num_iterations']
    loss_history = []
    for it in range(num_iterations):
        optimizer.zero_grad(model)                          # 1. 清空上一轮梯度
        model.grad = loss_obj.backward(model.get_params())  # 2. 反向传播：计算梯度
        optimizer.step(model)                               # 3. 更新参数
        loss_val = loss_obj.loss(model.get_params())
        loss_history.append(loss_val)
        if it % 100 == 0 or it == num_iterations - 1:
            print(f'Iteration {it + 1}/{num_iterations}: loss = {loss_val:.6f}')

    # ===== 4. 保存模型 ===== #
    print('\n===== 4. 保存模型 =====')
    model_path = model.save(os.path.join(runs_dir, 'logistic_model.npz'))
    print(f'模型已保存: {model_path}')

    # ===== 5. 测试模型（重新加载，验证参数可复现） ===== #
    print('\n===== 5. 测试模型 =====')
    model.load(model_path)
    pp = DataPostProcessing()
    report = pp.evaluate(model, dataset, threshold=config['threshold'])
    for name, metrics in report.items():
        print(f'{name}: loss={metrics["loss"]:.6f}, accuracy={metrics["accuracy"]:.4f}')

    # ===== 6. 可视化并保存结果 ===== #
    print('\n===== 6. 可视化并保存结果 =====')
    paths, _ = pp.run(model, dataset, loss_history, feature_names=dataset.feature_cols)
    for key, p in paths.items():
        print(f'{key}: {p}')

    # ===== 7. 保存配置文件 ===== #
    config_path = os.path.join(runs_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print(f'配置文件已保存: {config_path}')

    print('\n===== 全部流程完成 =====')


if __name__ == '__main__':
    main()
