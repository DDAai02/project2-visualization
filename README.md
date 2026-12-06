# Project 2 · Iris 分类器可视化

用同一组 Iris 数据比较逻辑回归和随机森林，再用三维图解释二分类逻辑回归的决策平面和预测概率。

## 复现

在终端依次执行以下命令。已有 Python 3.12 环境时，可以用自己的环境并跳过两条 Conda 命令。

```bash
git clone https://github.com/DDAai02/project2-visualization.git
cd project2-visualization
conda create -n project2-visualization python=3.12 -y
conda activate project2-visualization
python -m pip install -r requirements.txt
python main.py --completed --out reproduced
```

Iris 数据由 scikit-learn 自带，运行时会直接加载。命令运行完成后，终端应显示 `Unfinished plotting calls: 0`，七张图保存在 `reproduced/`。仓库的 `outputs/` 保存了本次实验的结果图。

## 结果

| 任务 | 图文件 | 看什么 |
| --- | --- | --- |
| Task 1 | [logistic_regions.png](outputs/logistic_regions.png)、[forest_regions.png](outputs/forest_regions.png) | 分类区域底色与真实样本叠加 |
| Task 1 | [logistic_probabilities.png](outputs/logistic_probabilities.png)、[forest_probabilities.png](outputs/forest_probabilities.png) | 三个类别的概率面板，共用 0–1 色标 |
| Task 2 | [boundary_3d.png](outputs/boundary_3d.png) | 二分类模型的 0.5 决策平面 |
| Task 3 | [probability_3d.png](outputs/probability_3d.png) | 三维探测点的 virginica 概率 |
| Task 4 | [boundary_probability_3d.png](outputs/boundary_probability_3d.png) | 平面与概率叠加，菱形点示例沿花瓣宽度穿过平面 |

二维实验使用花瓣长、花瓣宽，固定分层划分为 105 条训练样本和 45 条验证样本。逻辑回归在验证集答对 41/45（91.1%），随机森林答对 43/45（95.6%）。三维实验使用萼片宽、花瓣长和花瓣宽，用全部 100 条 versicolor 和 virginica 样本拟合，展示模型的边界与概率。

扩展图固定萼片宽为 3.00 cm、花瓣长为 5.00 cm。花瓣宽取 1.20 cm、约 1.57 cm、1.90 cm 时，模型预测为 virginica 的概率依次为 28.9%、50.0%、69.1%。

`main.py` 负责训练、调用绘图和保存结果，`tasks.py` 包含四个基础绘图函数及扩展函数。
