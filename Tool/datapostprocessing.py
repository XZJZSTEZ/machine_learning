'''数据后处理模块：训练完成后对结果进行可视化与保存。

联动说明：
    - 联动 data.dataset：通过 dataset.get_data(mode) 获取训练/验证/测试集数据
    - 联动 model.Model：通过 model.predict() 绘制决策边界、model.get_params() 保存权重
    - 联动 loss.Loss：通过 CrossEntropy 计算各数据集损失（evaluate）
    - 输出统一保存到 Engineering/runs 文件夹

典型用法：
    pp = DataPostProcessing()
    paths, report = pp.run(model, dataset, loss_history, feature_names=dataset.feature_cols)
'''

import os

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Source Han Sans SC', 'Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

__all__ = ['DataPostProcessing']


class DataPostProcessing:
    """数据后处理类：负责损失曲线、分类结果可视化，以及权重/报告的文本保存。"""

    def __init__(self, save_dir=None):
        if save_dir is None:
            # 默认保存到 Engineering/runs 目录
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            save_dir = os.path.join(base, 'runs')
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def _save_path(self, filename):
        return os.path.join(self.save_dir, filename)

    # ===================== 可视化 ===================== #

    def plot_loss(self, loss_history, title='损失函数随迭代次数变化',
                  filename='loss_curve.png', show=False):
        """绘制损失函数随迭代次数变化的曲线并保存。"""
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(loss_history) + 1), loss_history,
                 color='red', marker='o', markersize=3, linewidth=2)
        plt.xlabel('迭代次数', labelpad=5, loc='right')
        plt.ylabel('损失函数值', labelpad=5, loc='top')
        plt.title(title)
        plt.grid(True, linestyle='--', alpha=0.7)
        path = self._save_path(filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        if show:
            plt.show()
        plt.close()
        return path

    def plot_results(self, model, dataset, filename='dataset_results.png', show=False):
        """分别可视化训练集、验证集、测试集在决策边界上的分类结果。

        生成一张包含三个子图的图片，每个子图对应一个数据集，
        背景为模型预测概率，黑色虚线为 0.5 决策边界。
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        sets = [('训练集', 'train', 'o'), ('验证集', 'val', 's'), ('测试集', 'test', '^')]

        feature_names = getattr(dataset, 'feature_cols', ['x1', 'x2'])
        x_label, y_label = feature_names[0], feature_names[1]

        for ax, (name, mode, marker) in zip(axes, sets):
            X, y = dataset.get_data(mode)
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64).flatten()

            x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
            y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                                 np.linspace(y_min, y_max, 300))
            grid = np.c_[xx.ravel(), yy.ravel()]
            probs = model.predict(grid).reshape(xx.shape)

            ax.contourf(xx, yy, probs, levels=np.linspace(0, 1, 21), cmap='RdBu', alpha=0.6)
            ax.contour(xx, yy, probs, levels=[0.5], colors='black', linewidths=2, linestyles='--')
            ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm',
                       marker=marker, edgecolors='black', s=60)
            ax.set_xlabel(f'{x_label} (标准化)')
            ax.set_ylabel(f'{y_label} (标准化)')
            ax.set_title(name)
            ax.grid(True, alpha=0.3)

        fig.suptitle('模型分类结果（决策边界）')
        plt.tight_layout()
        path = self._save_path(filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        if show:
            plt.show()
        plt.close()
        return path

    # ===================== 文本保存 ===================== #

    def save_weights(self, model, filename='weights.txt', feature_names=None):
        """将训练后得到的权重以文本形式保存到 runs 文件夹。"""
        w = model.get_params()
        if feature_names is None:
            feature_names = [f'w{i}' for i in range(1, len(w))]
        names = ['偏置 w0'] + [str(n) for n in feature_names]

        lines = ['训练后的模型权重', '=' * 40]
        for name, val in zip(names, w):
            lines.append(f'{name}: {val:.8f}')
        lines.append('=' * 40)
        lines.append(f'参数总数: {len(w)}')

        path = self._save_path(filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        return path

    def save_loss_log(self, loss_history, filename='loss_log.txt'):
        """将损失历史保存为文本文件。"""
        lines = ['迭代次数\t损失函数值']
        for i, loss in enumerate(loss_history):
            lines.append(f'{i + 1}\t{loss:.8f}')
        path = self._save_path(filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        return path

    def save_report(self, report, filename='report.txt'):
        """将评估报告保存为文本文件。"""
        lines = ['模型评估报告', '=' * 40]
        for name, metrics in report.items():
            lines.append(f"{name}: loss={metrics['loss']:.6f}, "
                         f"accuracy={metrics['accuracy']:.4f}, n={metrics['n']}")
        lines.append('=' * 40)
        path = self._save_path(filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        return path

    # ===================== 评估（联动 loss 模块） ===================== #

    def evaluate(self, model, dataset, threshold=0.5):
        """计算训练/验证/测试集的损失与准确率。

        联动 loss.Loss.CrossEntropy 计算损失，联动 model 计算准确率。
        """
        from loss.Loss import CrossEntropy

        report = {}
        for name, mode in [('train', 'train'), ('val', 'val'), ('test', 'test')]:
            X, y = dataset.get_data(mode)
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)

            # 拼接偏置列，构造交叉熵损失
            X_bias = np.hstack([np.ones((X.shape[0], 1)), X])
            loss_val = CrossEntropy(X_bias, y).loss(model.get_params())

            y_pred = (model.predict(X).flatten() >= threshold).astype(int)
            acc = float(np.mean(y_pred == y.flatten()))

            report[name] = {'loss': loss_val, 'accuracy': acc, 'n': len(y)}
        return report

    # ===================== 一键后处理 ===================== #

    def run(self, model, dataset, loss_history, feature_names=None, prefix=''):
        """一键完成全部后处理：损失曲线、结果可视化、权重/日志/报告保存。

        :return: (保存路径字典, 评估报告字典)
        """
        paths = {
            'loss_curve': self.plot_loss(loss_history, filename=f'{prefix}loss_curve.png'),
            'results': self.plot_results(model, dataset, filename=f'{prefix}dataset_results.png'),
            'weights': self.save_weights(model, filename=f'{prefix}weights.txt',
                                         feature_names=feature_names),
            'loss_log': self.save_loss_log(loss_history, filename=f'{prefix}loss_log.txt'),
        }
        report = self.evaluate(model, dataset)
        paths['report'] = self.save_report(report, filename=f'{prefix}report.txt')
        return paths, report
