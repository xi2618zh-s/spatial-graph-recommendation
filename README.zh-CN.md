# Spatial Graph Recommendation

**空间感知的 POI 推荐系统：从图召回到 GBDT 排序与 FAISS 服务**

[![tests](https://github.com/xi2618zh-s/spatial-graph-recommendation/actions/workflows/ci.yml/badge.svg)](https://github.com/xi2618zh-s/spatial-graph-recommendation/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179)
![FAISS](https://img.shields.io/badge/FAISS-0467DF)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

[English](README.md) | 简体中文

用户下一步会去哪里？本项目在 Gowalla 签到数据集（29,858 个用户、40,981 个 POI）上实现了完整的两阶段推荐系统：考虑地理位置的图召回、避免时间泄漏的特征排序、偏差与分群诊断，以及基于 ANN 的推荐接口。

![六个召回模型的 Recall@20](docs/assets/retrieval_recall20.png)

## 亮点

- **Spatial-LightGCN：** 在 LightGCN 中加入地理邻近的 POI-POI 边，Recall@20 从 0.177 提升到 **0.183（相对 +3.45%）**。
- **两阶段排序：** 在 Top-200 已覆盖 93.5% 目标的候选集上，24 维特征的 GBDT 排序把 Recall@20 从 **0.41 提升到 0.58**。
- **不只看准确率：** 排序后目录覆盖率从 0.33 升到 0.55，长尾曝光从 0.05 升到 0.20；并对 FAISS Flat / HNSW / IVF 做了服务性能对比。

## 工作原理

```mermaid
flowchart LR
    D["Gowalla 签到 + 坐标"] --> B["基线：Popularity / ItemCF / MF-BPR"]
    D --> G["图与序列模型：LightGCN / Spatial-LightGCN / SASRec"]
    B --> C["Top-K 候选"]
    G --> C
    C --> F["时点特征：用户、物品、空间、上下文"]
    F --> R["排序：LR / GBDT"]
    R --> E["评估：Recall、MRR、NDCG、分群、偏差"]
    G --> A["FAISS 索引：Flat / HNSW / IVF"]
    A --> S["FastAPI /recommend"]
```

1. **召回：** Spatial-LightGCN 在用户-POI 图上加入地理邻居之间的加权 POI-POI 边（10 个邻居、最远 100 km、高斯带宽 0.21 km、`lambda_spatial=0.3`）。
2. **候选：** 冻结召回模型，为每个用户生成 Top-200 候选。
3. **排序：** 特征只使用预测时刻*之前*的用户历史，并有泄漏测试保证。
4. **服务：** 物品向量写入 FAISS 索引，FastAPI 返回排序后的 POI 及各阶段耗时。

## 结果

### 召回

| 模型 | Recall@20 | NDCG@20 |
|---|---:|---:|
| Popularity | 0.04163 | 0.03169 |
| ItemCF | 0.11787 | 0.08610 |
| MF-BPR | 0.12950 | 0.10760 |
| SASRec | 0.12577 | 0.09961 |
| LightGCN（复现） | 0.17724 | 0.15123 |
| **Spatial-LightGCN** | **0.18335** | **0.15638** |

数据来源：[`experiments/results/summary.csv`](experiments/results/summary.csv)。方法说明：[`docs/01_spatial_lightgcn.md`](docs/01_spatial_lightgcn.md)。

### 候选生成与排序

冻结的 Spatial-LightGCN 候选集 Recall@50/100/200 为 0.655 / 0.825 / 0.935。

![GBDT 特征消融](docs/assets/ranking_ablation.png)

| 方法 | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|
| 按召回分排序 | 0.41103 | 0.10025 | 0.16714 |
| 逻辑回归 | 0.50368 | 0.20470 | 0.27073 |
| **GBDT** | **0.57714** | **0.24867** | **0.32102** |

数据来源：[`experiments/results/ranking_eval.csv`](experiments/results/ranking_eval.csv)。详见 [`docs/03_two_stage_ranking.md`](docs/03_two_stage_ranking.md)。

### 诊断

排序模型在每个用户活跃度分组上都更准确，并把曝光进一步分散到长尾。

<p align="center">
  <img src="experiments/results/figures/slice_recall_by_user_activity.png" width="49%" alt="按用户活跃度分组的 Recall@20（95% bootstrap 置信区间）">
  <img src="experiments/results/figures/recommendation_distance_distribution.png" width="49%" alt="用户到推荐 POI 的距离分布">
</p>

![覆盖率、长尾曝光与流行度提升](experiments/results/figures/popularity_coverage_tradeoff.png)

流行度提升倍数从 8.52× 降到 5.87×。详见 [`docs/04_business_slices.md`](docs/04_business_slices.md)。

### ANN 服务

| 索引 | 相对精确检索的 Recall@200 | P50 延迟 | P95 延迟 | 构建时间 | 磁盘 |
|---|---:|---:|---:|---:|---:|
| Flat | 1.000 | 1.60 ms | 2.64 ms | 0.01 s | 10.5 MB |
| HNSW | 0.875（`efSearch=1024`） | 0.77 ms | 1.15 ms | 2.25 s | 21.6 MB |
| IVF | 0.999（`nprobe=64`） | 0.59 ms | 0.96 ms | 0.13 s | 10.8 MB |

约 4.1 万个物品时，精确检索已经足够快，是很好的默认选择。延迟取自 `efSearch=256` / `nprobe=8`，召回率取自测试的最高设置，两条曲线见 [`docs/05_ann_serving.md`](docs/05_ann_serving.md)。

## 快速开始

推荐 Python 3.11。测试、排序、诊断和服务用 CPU 即可；图模型训练在 GPU 上快得多。

```bash
git clone https://github.com/xi2618zh-s/spatial-graph-recommendation.git
cd spatial-graph-recommendation
python -m pip install -r requirements.txt
python -m pytest -q
```

干净克隆即可运行自包含测试，需要生成数据或模型的检查会自动跳过。完整流程需要先下载 SNAP Gowalla 签到数据（见[数据](#数据)），命令见[英文版 README](README.md#quick-start)。

构建索引和模型后，`GET /recommend?user_id=0&k=10` 返回用户 ID、所用索引、召回与排序模型名、各阶段耗时，以及包含 `item_id`、`candidate_score`、`ranked_score`、`candidate_rank` 的推荐列表。README 中的图可用 `python scripts/make_readme_figures.py` 重新生成。

## 可复现性

- 每个公开指标都对应已提交的 CSV/JSON 结果和带版本的 YAML 配置。
- 保存并恢复随机数状态，训练中断后可精确续跑。
- 结果行按运行名幂等写入，续跑不会产生重复记录。
- GitHub Actions 在干净克隆上运行 CPU 测试。
- 排序目标在官方训练集内部按 leave-last-out 构建，泄漏测试覆盖留出目标、仅前缀统计和确定性采样。更严格的四层时间协议（`ranking-v2`）在评估完成前单独保存。

## 数据

| 文件 | 来源 | 作用 |
|---|---|---|
| `data/gowalla/{train,test,user_list,item_list}.txt` | [LightGCN 仓库](https://github.com/kuandeng/LightGCN) | 官方划分，已提交 |
| `data/raw/loc-gowalla_totalCheckins.txt.gz` | [SNAP Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) | 坐标和时间戳，未提交 |

SNAP 压缩包的 SHA-256：`c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0`。

<details>
<summary><strong>局限性</strong></summary>

- 召回实验沿用原始 LightGCN 协议，官方测试集指标参与了早停；这些数字用于复现和敏感性分析，不代表未触碰的最终测试结果。
- 排序阶段用官方训练集内部的时点目标避免了这一问题，但核心数字依赖一个冻结的召回模型和一种数据划分。
- 尚未提交多随机种子实验，因此不声称 Spatial-LightGCN 的提升在不同初始化下都稳定。
- 官方划分中没有严格的冷启动用户或物品，因此未评估冷启动效果。
- ANN 耗时与机器和数据规模有关。
- FastAPI 服务只是本地演示，不是生产部署。

</details>

## 许可

尚未选择开源许可证。代码可供查看和评估，适用一般版权规则。
