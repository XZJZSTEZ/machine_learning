# 梯度下降优化算法工程化实践（Engineering）

一个**从零实现、不依赖任何深度学习框架**的机器学习工程化项目。整个项目基于 `numpy` 实现，采用 PyTorch 风格的训练范式（`zero_grad → forward → backward → step`），涵盖了从数据加载、损失函数、优化器、模型、训练主流程到结果后处理的完整链路。

> 数据集：`Social_Network_Ads.csv`（社交网络广告购买预测，二分类）

---

## 项目结构

```
Engineering/
├── data/                          # 数据处理模块
│   ├── __init__.py
│   ├── dataset.py                 # 数据读取、预处理、标准化、迭代器
│   └── Social_Network_Ads.csv     # 数据集
├── loss/                          # 损失函数模块
│   ├── __init__.py
│   └── Loss.py                    # LossBase / MSE / CrossEntropy
├── optim/                         # 优化器模块
│   ├── __init__.py
│   └── optimizer.py               # 8 种梯度下降优化器
├── model/                         # 模型模块
│   ├── __init__.py
│   └── Model.py                   # ModelBase / LinearRegression / LogisticRegression
├── main/                          # 主程序
│   └── main.py                    # 串起完整训练流程
├── Tool/                          # 工具模块
│   ├── __init__.py
│   └── datapostprocessing.py      # 结果可视化与保存
├── compare_optimizers.py          # 八优化器收敛对比脚本
├── runs/                          # 运行结果输出（可加入 .gitignore）
└── README.md
```

---

## 功能特性

- **8 种梯度下降优化器**：SGD、BGD、Momentum、NAG、Adagrad、RMSprop、AdaDelta、Adam
- **2 种损失函数**：MSE（均方误差）、CrossEntropy（交叉熵）
- **2 种模型**：LinearRegression（线性回归）、LogisticRegression（逻辑回归）
- **完整数据流水线**：数据预处理、拆分（训练 70% / 验证 15% / 测试 15%）、Z-score 标准化、迭代器协议
- **参数持久化**：模型参数保存/加载（`.npz`）、权重/损失/报告文本导出
- **结果可视化**：损失曲线、决策边界图

---

## 环境依赖

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | 3.x | 建议 3.8+ |
| numpy | 任意较新版本 | 核心计算 |
| matplotlib | 任意较新版本 | 可视化 |

安装依赖：

```bash
pip install numpy matplotlib
```

---

## 快速开始

```bash
cd Engineering
python main/main.py            # 完整训练流程
python compare_optimizers.py   # 八优化器收敛对比
```

程序会自动完成以下流程：

1. 加载并预处理数据（拆分 + 标准化）
2. 创建模型与优化器
3. 训练模型（PyTorch 风格循环）
4. 保存模型参数
5. 测试模型（重新加载验证）
6. 可视化并保存结果
7. 保存配置文件

运行结束后，所有结果输出到 `runs/` 目录：

| 文件 | 说明 |
|------|------|
| `logistic_model.npz` | 训练后的模型参数 |
| `loss_curve.png` | 损失函数随迭代次数变化曲线 |
| `dataset_results.png` | 训练/验证/测试集决策边界可视化 |
| `weights.txt` | 训练后的权重（文本） |
| `loss_log.txt` | 损失历史记录 |
| `report.txt` | 评估报告（loss + accuracy） |
| `config.json` | 训练配置 |
| `optimizer_comparison.png` | 八优化器收敛对比图（运行对比脚本生成） |

---

## 各模块说明

### 1. data —— 数据处理模块

`DataProcessing` 类负责数据读取、预处理、标准化，并实现迭代器协议。

```python
from data.dataset import DataProcessing

dataset = DataProcessing()              # 读取 Social_Network_Ads.csv
dataset.process_data()                  # 拆分 训练70% / 验证15% / 测试15%
dataset.standard_data()                 # Z-score 标准化（仅用训练集统计量）

# 迭代器：默认迭代训练集，可切换
dataset.set_mode('train')               # 'train' / 'val' / 'test'
for xi, yi in dataset:
    ...
```

### 2. loss —— 损失函数模块

提供损失函数基类 `LossBase`，以及两种损失函数。每个损失函数都有 `loss(w)`（损失值）和 `backward(w)`（梯度）两个方法。

```python
from loss.Loss import MSE, CrossEntropy

loss = CrossEntropy(X_bias, y)          # X_bias 需含偏置列
value = loss.loss(w)                    # 损失值
grad = loss.backward(w)                 # 梯度（一维数组）
```

### 3. optim —— 优化器模块

提供优化器基类 `OptimizerBase` 和 **8 种梯度下降优化器**，超参数均可在构造时手动调节。

| 优化器 | 核心思想 | 可调超参数 |
|--------|----------|------------|
| `SGD` | 随机梯度下降 | `lr`, `weight_decay` |
| `BGD` | 批量梯度下降 | `lr`, `weight_decay` |
| `Momentum` | 动量加速 | `lr`, `momentum`, `weight_decay` |
| `NAG` | Nesterov 前瞻 | `lr`, `momentum`, `weight_decay` |
| `Adagrad` | 自适应学习率（累积平方梯度） | `lr`, `eps`, `weight_decay` |
| `RMSprop` | 二阶矩滑动平均 | `lr`, `decay`, `eps`, `weight_decay` |
| `AdaDelta` | 无需学习率 | `rho`, `eps`, `weight_decay` |
| `Adam` | 一阶+二阶矩 + 偏差校正 | `lr`, `beta1`, `beta2`, `eps`, `weight_decay` |

统一接口：

```python
from optim.optimizer import Adam

optimizer = Adam(lr=0.1)
optimizer.zero_grad(model)              # 清空上一轮梯度
optimizer.step(model)                   # 按算法更新参数
```

### 4. model —— 模型模块

提供模型基类 `ModelBase`，以及线性回归、逻辑回归两种模型。包含参数管理、预测、保存/加载、训练编排。

```python
from model.Model import LogisticRegression

model = LogisticRegression(n_features=2)
model.get_params()                      # 获取参数
model.set_params(w)                     # 设置参数
model.predict(X)                        # 获取预测值
model.save('model.npz')                 # 保存参数
model.load('model.npz')                 # 加载参数
model.fit(X, y, CrossEntropy, optimizer)  # 训练（可选）
```

### 5. main —— 主程序

`main.py` 串联完整流程，训练循环采用 PyTorch 风格：

```python
for it in range(num_iterations):
    optimizer.zero_grad(model)                          # 1. 清空梯度
    model.grad = loss_obj.backward(model.get_params())  # 2. 反向传播
    optimizer.step(model)                               # 3. 更新参数
```

### 6. Tool —— 数据后处理模块

`DataPostProcessing` 类负责结果可视化与保存：

```python
from Tool.datapostprocessing import DataPostProcessing

pp = DataPostProcessing()
pp.plot_loss(loss_history)              # 损失曲线
pp.plot_results(model, dataset)         # 决策边界（三数据集）
pp.save_weights(model)                  # 权重文本
pp.evaluate(model, dataset)             # 评估报告
```

---

## 模块联动关系

```
data/dataset.py  ──(X, y)──►  model/Model.py  ──(w)──►  loss/Loss.py
                                   │                        │
                                   │                    backward(w) 梯度
                                   ▼                        │
                             optim/optimizer.py  ◄──────────┘
                                   │ step(model) 更新参数
                                   ▼
                          Tool/datapostprocessing.py  （可视化 + 保存）
```

---

## 训练结果示例

以 `Adam(lr=0.1)` 训练 1000 次迭代为例：

| 数据集 | Loss | Accuracy |
|--------|------|----------|
| 训练集 | 0.3731 | 83.21% |
| 验证集 | 0.3540 | 83.33% |
| 测试集 | 0.2375 | 86.67% |

---

## 优化器收敛对比

运行 `compare_optimizers.py`，可在同一数据集上对比八个优化器的收敛速度：

```bash
python compare_optimizers.py
```

结果保存到 `runs/optimizer_comparison.png`。各优化器从相同的零权重出发（初始 loss 均为 0.6931），训练 500 次迭代后：

| 优化器 | 最终 Loss |
|--------|-----------|
| SGD | 0.3731 |
| BGD | 0.3731 |
| Momentum | 0.3731 |
| NAG | 0.3731 |
| Adagrad | 0.3731 |
| RMSprop | 0.3731 |
| AdaDelta | 0.3809 |
| Adam | 0.3731 |

> 收敛速度上，SGD / BGD / Momentum / NAG / Adam 较快，RMSprop 次之，AdaDelta（无学习率）最慢。

---

## License

本项目仅用于学习与算法实践。
