# MovieLens-100k 协同过滤电影推荐系统

本项目用于《Python 机器学习》课程大作业，基于 MovieLens-100k 数据集实现两种协同过滤推荐算法：

- 基于用户的协同过滤推荐算法
- 基于电影项目的协同过滤推荐算法

项目可以直接用 PyCharm 打开并运行 `main.py`。

## 目录结构

```text
movielens_cf_project/
├── main.py
├── requirements.txt
├── README.md
├── results/
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_loader.py
    ├── collaborative_filtering.py
    └── evaluation.py
```

## 数据集位置

默认优先读取项目内部的 MovieLens-100k 数据集：

```text
ml-100k/u.data
ml-100k/u.item
ml-100k/u.user
```

如果项目内部没有 `ml-100k` 文件夹，程序会自动尝试读取同级上层目录中的 `../ml-100k`。如果目录仍然不同，可以修改 `src/config.py` 中的 `DATA_DIR`。

也可以在运行前设置环境变量 `MOVIELENS_DATA_DIR` 指向数据集目录。

## 依赖安装

在 PyCharm 终端中进入项目目录后运行：

```bash
pip install -r requirements.txt
```

项目只依赖 `numpy` 和 `pandas`。

## 运行方式

在 PyCharm 中打开 `movielens_cf_project` 文件夹，然后运行：

```bash
python main.py
```

默认配置：

- 随机种子：`42`
- 训练集/测试集划分：`80% / 20%`
- 邻居数：`K=30`
- 推荐用户：`user_id=1`
- 推荐数量：`Top-10`

## 输出结果

程序会在控制台输出：

- 数据集基本信息
- 用户协同过滤和项目协同过滤的 RMSE、MAE、耗时
- 指定用户的 Top-N 推荐电影
- 结果文件保存路径

运行后会生成：

```text
results/metrics.csv
results/recommendations_user_1.csv
results/run_summary.txt
```

## 算法说明

用户协同过滤先计算用户之间的评分相似度，再根据相似用户对目标电影的评分预测当前用户可能给出的评分。

项目协同过滤先计算电影之间的评分相似度，再根据目标用户已经评价过的相似电影预测其对未观看电影的评分。

本项目使用余弦相似度衡量相似性，并采用 Top-K 邻居进行评分预测。若目标用户或目标电影缺少可用邻居，则回退到用户均值、电影均值或全局均值，保证程序可以稳定完成推荐。
