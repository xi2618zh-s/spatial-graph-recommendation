# Spatial Graph Recommendation

**Location-aware POI recommendation, from graph retrieval to GBDT ranking and FAISS serving**

[![tests](https://github.com/xi2618zh-s/spatial-graph-recommendation/actions/workflows/ci.yml/badge.svg)](https://github.com/xi2618zh-s/spatial-graph-recommendation/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179)
![FAISS](https://img.shields.io/badge/FAISS-0467DF)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

English | [简体中文](README.zh-CN.md)

Which places will a user visit next? This project builds a complete two-stage recommender on the Gowalla check-in dataset (29,858 users, 40,981 POIs): graph-based candidate retrieval that knows where places are, a feature-based ranker that avoids time leakage, bias and slice diagnostics, and an ANN-backed API.

![Recall@20 of six retrieval models](docs/assets/retrieval_recall20.png)

## Highlights

- **Spatial-LightGCN:** adding geographic POI-POI edges to LightGCN raises Recall@20 from 0.177 to **0.183 (+3.45%)**.
- **Two-stage ranking:** a 24-feature GBDT ranker lifts Recall@20 from **0.41 to 0.58** on a candidate pool that already covers 93.5% of targets at K=200.
- **Beyond accuracy:** the ranker also raises catalog coverage from 0.33 to 0.55 and tail exposure from 0.05 to 0.20; FAISS Flat / HNSW / IVF are benchmarked for serving.

## How it works

```mermaid
flowchart LR
    D["Gowalla check-ins + coordinates"] --> B["Baselines: Popularity / ItemCF / MF-BPR"]
    D --> G["Graph & sequence models: LightGCN / Spatial-LightGCN / SASRec"]
    B --> C["Top-K candidates"]
    G --> C
    C --> F["Point-in-time features: user, item, spatial, context"]
    F --> R["Ranker: LR / GBDT"]
    R --> E["Evaluation: Recall, MRR, NDCG, slices, bias"]
    G --> A["FAISS index: Flat / HNSW / IVF"]
    A --> S["FastAPI /recommend"]
```

1. **Retrieval.** Spatial-LightGCN augments the user-POI graph with weighted POI-POI edges between geographic neighbours (10 neighbours, max 100 km, Gaussian bandwidth 0.21 km, `lambda_spatial=0.3`).
2. **Candidates.** The frozen retrieval model produces a top-200 pool per user.
3. **Ranking.** Features are computed only from each user's history *before* the prediction time; leakage tests guard this.
4. **Serving.** Item embeddings go into a FAISS index; FastAPI returns ranked POIs with per-stage timing.

## Results

### Retrieval

| Model | Recall@20 | NDCG@20 |
|---|---:|---:|
| Popularity | 0.04163 | 0.03169 |
| ItemCF | 0.11787 | 0.08610 |
| MF-BPR | 0.12950 | 0.10760 |
| SASRec | 0.12577 | 0.09961 |
| LightGCN (reproduced) | 0.17724 | 0.15123 |
| **Spatial-LightGCN** | **0.18335** | **0.15638** |

Source: [`experiments/results/summary.csv`](experiments/results/summary.csv). Method notes: [`docs/01_spatial_lightgcn.md`](docs/01_spatial_lightgcn.md).

### Candidate generation and ranking

The frozen Spatial-LightGCN pool reaches Recall@50/100/200 of 0.655 / 0.825 / 0.935.

![GBDT feature ablation](docs/assets/ranking_ablation.png)

| Method | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|
| Retrieval-score sort | 0.41103 | 0.10025 | 0.16714 |
| Logistic regression | 0.50368 | 0.20470 | 0.27073 |
| **GBDT** | **0.57714** | **0.24867** | **0.32102** |

Source: [`experiments/results/ranking_eval.csv`](experiments/results/ranking_eval.csv). Details: [`docs/03_two_stage_ranking.md`](docs/03_two_stage_ranking.md).

### Diagnostics

The ranker is more accurate for every user-activity bucket and spreads exposure further into the long tail.

<p align="center">
  <img src="experiments/results/figures/slice_recall_by_user_activity.png" width="49%" alt="Recall@20 by user-activity bucket with 95% bootstrap CI">
  <img src="experiments/results/figures/recommendation_distance_distribution.png" width="49%" alt="Distance from user to recommended POIs">
</p>

![Coverage, tail exposure and popularity lift](experiments/results/figures/popularity_coverage_tradeoff.png)

Popularity lift falls from 8.52× to 5.87×. See [`docs/04_business_slices.md`](docs/04_business_slices.md).

### ANN serving

| Index | Recall@200 vs exact | P50 latency | P95 latency | Build time | Disk |
|---|---:|---:|---:|---:|---:|
| Flat | 1.000 | 1.60 ms | 2.64 ms | 0.01 s | 10.5 MB |
| HNSW | 0.875 at `efSearch=1024` | 0.77 ms | 1.15 ms | 2.25 s | 21.6 MB |
| IVF | 0.999 at `nprobe=64` | 0.59 ms | 0.96 ms | 0.13 s | 10.8 MB |

At about 41K items, exact search is already fast enough to be a strong default. Latency is reported at `efSearch=256` / `nprobe=8`; recall at the highest tested setting. Both sweeps are in [`docs/05_ann_serving.md`](docs/05_ann_serving.md).

## Quick start

Python 3.11 is recommended. CPU is enough for tests, ranking, diagnostics and serving; graph training is much faster on a GPU.

```bash
git clone https://github.com/xi2618zh-s/spatial-graph-recommendation.git
cd spatial-graph-recommendation
python -m pip install -r requirements.txt
python -m pytest -q
```

A clean clone runs the self-contained tests and skips checks that need generated data or checkpoints. To rebuild the full pipeline, download the SNAP Gowalla check-ins (see [Data](#data)), then:

```bash
python scripts/prepare_data.py
python scripts/train.py --config configs/mf_gowalla.yaml

# Candidates, ranking and diagnostics
python scripts/build_ranking_data.py --config configs/ranking_data.yaml
python scripts/evaluate_pipeline.py --config configs/ranking_data.yaml
python scripts/evaluate_slices.py --config configs/ranking_data.yaml

# ANN benchmark and API
python scripts/build_ann_index.py --config configs/ann_index.yaml
python scripts/benchmark_serving.py --config configs/ann_index.yaml
uvicorn src.serving.app:app --reload
```

Once the index and models are built, `GET /recommend?user_id=0&k=10` returns:

```text
{
  "user_id": 0,
  "index_used": "flat",
  "recall_run": "<retrieval run name>",
  "ranker": "ranker_gbdt",
  "timing_ms": {"retrieval": ..., "feature_and_rank": ...},
  "recommendations": [
    {"item_id": ..., "candidate_score": ..., "ranked_score": ..., "candidate_rank": ...},
    ...
  ]
}
```

`GET /health` reports service status. README figures are regenerated with `python scripts/make_readme_figures.py`.

## Repository structure

```text
configs/                versioned experiment and serving configurations
data/gowalla/           official LightGCN split and ID mappings (committed)
src/data/               datasets, graph construction, temporal splits, sampling
src/models/             MF, LightGCN, Spatial-LightGCN, SASRec
src/features/           point-in-time user, item, cross and context features
src/train/              retrieval and ranking trainers
src/eval/               ranking, bootstrap, bias and slice evaluation
src/serving/            FAISS search and FastAPI app
scripts/                reproducible entry points
experiments/results/    committed metric tables, diagnostics and figures
tests/                  leakage, reproducibility, resume, ANN and smoke tests
docs/                   method and result notes
```

## Reproducibility

- Every published metric maps to a committed CSV/JSON result and a versioned YAML config.
- Random-number state is saved and restored, so interrupted training resumes exactly.
- Result rows are idempotent by run name, so resumed runs never duplicate entries.
- GitHub Actions runs the clean-clone CPU test suite.
- Ranking targets use leave-last-out inside the official train split; leakage tests cover held-out targets, prefix-only statistics and deterministic sampling. A stricter four-layer temporal protocol (`ranking-v2`) is kept separate until its evaluation is complete.

## Data

| File | Source | Role |
|---|---|---|
| `data/gowalla/{train,test,user_list,item_list}.txt` | [LightGCN repository](https://github.com/kuandeng/LightGCN) | Official split; committed |
| `data/raw/loc-gowalla_totalCheckins.txt.gz` | [SNAP Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) | Coordinates and timestamps; not committed |

Expected SHA-256 of the SNAP archive: `c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0`.

<details>
<summary><strong>Limitations</strong></summary>

- Retrieval runs follow the original LightGCN protocol, where official-test metrics informed early stopping. They support reproduction and sensitivity analysis, not an untouched final-test claim.
- The ranking stage avoids this with point-in-time targets inside official train, but its headline numbers depend on one frozen retrieval checkpoint and one split.
- Multi-seed training is not yet committed, so the Spatial-LightGCN gain is not claimed to be stable across seeds.
- The official split has no strict cold-start users or items, so cold-start quality is not evaluated.
- ANN timings are machine- and scale-specific.
- The FastAPI service is a local demonstration, not a production deployment.

</details>

## License

No open-source license has been selected yet. The code is available for viewing and evaluation; normal copyright applies.
