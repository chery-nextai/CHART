<h1 align="center">CHART: Configuration History for Adaptive Retrieval Tuning</h1>

<p align="center">
  <a href="https://github.com/chery-nextai">Chenchen Zhao</a><sup>*</sup>,
  <a href="https://github.com/chery-nextai">Yi Wei</a><sup>*</sup>,
  <a href="https://github.com/chery-nextai">Zhengyu Chen</a>,
  <a href="https://github.com/chery-nextai">Ma Xiao</a>,
  <a href="https://github.com/chery-nextai">Yijun Chen</a>,
  <a href="https://github.com/chery-nextai">Zhiquan Hu</a>,
  <a href="https://github.com/chery-nextai">Chao Han</a>,
  <a href="https://github.com/chery-nextai">Xiao Zhang</a><sup>†</sup>,
  <a href="https://github.com/chery-nextai">Chuang Dai</a>
</p>

<p align="center">NEXTAI Research Institute, Chery Group.</p>

<p align="center"><sub>* Equal contribution. † Corresponding author.</sub></p>

<p align="center">
  Budgeted configuration search for multimodal retrieval-augmented generation
</p>

<p align="center">
  <a href="#-overview">Overview</a> ·
  <a href="#-method">Method</a> ·
  <a href="#-demo">Demo</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-getting-started">Getting started</a> ·
  <a href="#-reproducibility">Reproducibility</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Search space" src="https://img.shields.io/badge/Search%20space-288%20configurations-086B13">
  <img alt="Budget" src="https://img.shields.io/badge/Budget-30%20evaluations-101578">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-760E80"></a>
</p>

## 💡 Overview

The best retrieval setup depends on the document collection. **CHART** searches text and image retrieval depth, chunk size, and embedding backend within a fixed budget, using observed rewards to choose each next configuration. It returns the highest-scoring configuration it evaluated.

**Redundancy-Discounted Support (RDS)** scores reference-answer support while discounting repeated facts. CHART selects the next configuration using trial memory and a distance-based exploration bonus; it uses no LLM for search decisions.

## 🧭 Method

<p align="center">
  <img src="assets/chart_framework.svg" alt="CHART framework: configuration search, episodic memory, geometry-aware selection, evidence retrieval, and reward feedback" width="100%">
</p>

Each configuration is a tuple of four choices:

| Component | Values |
| --- | --- |
| Text top-*k* | `5`, `10`, `20`, `40` |
| Image top-*k* | `0`, `1`, `3`, `5`, `10`, `20` |
| Chunk size | `64`, `128`, `256`, `512` |
| Embedding backend | `jina_nano`, `jina_small`, `qwen3_vl_2b` |

The search space has **288 configurations**. Each run starts with five shared evaluations, then makes 25 selections. CHART estimates each untried configuration's reward from its five nearest trials, adds a distance-based exploration bonus, and evaluates the highest-utility option.

For a question *q*, RDS combines the judge's support probability and expected semantic redundancy:

```text
reward(q) = P(support | q, evidence) × [1 − 0.5 × E(redundancy | q, evidence)]
configuration reward = mean reward(q) over the fixed question set
```

Images are transcribed into question-independent facts. RDS is an **evidence-level proxy**, not a recall metric or a direct measure of answer accuracy.

## 🎬 Demo

<p align="center">
  <img src="assets/chart_demo.gif" alt="Illustrative CHART vs Random 30-step reward trajectories for Pharmaceuticals, Finance EN, and TechSlides" width="100%">
</p>

<p align="center"><em>Illustrative trajectories selected post hoc; scores use historical JEV models. The complete 20-seed comparison below is the primary quantitative result.</em></p>

## 📈 Results

We compare CHART with Random, coordinate descent, TPE, and an LLM controller on three document collections. Each uses 50 fixed questions and 20 paired seeds; methods share five starting configurations and a 30-evaluation budget. **Reward@k** is the best RDS reward in the first *k* evaluations, averaged across seeds.

| Dataset | CHART @10 | Random @10 | CHART @30 | Random @30 | Coordinate descent @30 | TPE @30 | LLM @30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pharmaceuticals | **0.6881** | 0.6792 | **0.6969** | 0.6848 | 0.6950 | 0.6919 | 0.6886 |
| Finance EN | **0.7244** | 0.7074 | **0.7359** | 0.7203 | 0.7337 | 0.7326 | 0.7243 |
| Techslides | **0.7516** | 0.7473 | 0.7627 | 0.7532 | **0.7628** | 0.7601 | 0.7601 |

These are the complete **20-seed** results. CHART's mean Reward@30 is higher than Random's on all three datasets; coordinate descent is slightly higher on Techslides. Values are point estimates.

<p align="center">
  <img src="assets/chart_budget_curves.svg" alt="CHART reward curves over 20 paired seeds across Pharma, Finance, TechSlides, and their macro average" width="100%">
</p>

<p align="center"><em>Mean best-so-far RDS reward over 20 paired seeds; shading shows ±1 standard error. The macro panel averages the three datasets within each seed before computing uncertainty.</em></p>

## 🔧 Getting started

Clone the repository and enter its root directory.

```bash
git clone https://github.com/chery-nextai/CHART.git chart
cd chart
```

### Verify recorded results offline

With Python 3.10 or newer, run:

```bash
python3 scripts/verify_results.py
```

The standard library is sufficient. The script reads
`results/recorded_checkpoints.csv`, recomputes dataset statistics and equal-weight
macro-averages across matched seeds, checks the supplied reference means and
sample standard deviations, and writes CSV tables and `main_table.txt` to
`results/recomputed/`. There are 1,500 recorded dataset-level observations:
3 datasets x 20 seeds x 5 methods x 5 checkpoints. The inputs are recorded
best-so-far rewards, not new model outputs. `results/PROVENANCE.json` describes
the policy mapping and aggregation. This verifies reported numerical summaries;
it does not rerun the search policies or regenerate missing per-step trajectories.

### Set up an online search

The search code requires a prepared corpus, 15 Elasticsearch indexes per dataset,
local embedding weights, a vision endpoint, and access to the original judge.
Full corpora, weights, indexes, and credentials are not part of this archive.
The original judge and corpus snapshots must be provisioned separately.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` locally. Do not publish that file. Keep the Elasticsearch client and
server versions compatible. The supplied requirements specify dependency ranges,
not a tested full-environment lockfile; provisioning model runtimes depends on
the target GPU and installed model implementations.

The historical evaluator identifier is `Jev_AO` in the frozen run configuration.
An equivalent externally accessible endpoint is not bundled. Configure the actual
judge URL, model identifier and credentials independently. The `openai_chat`
adapter is available for experiments with a substitute judge, but such outputs
are not a reproduction of the original reward surface or reported scores.

### Prepare data and indexes

The fixed 50-question panels with reference answers are included under
`datasets/ao_ready_v1_subsets/<dataset>/qa_screened50.json`.
These normalized files have been checked against the supplied original-name panels.

Original dataset resources:

- Pharma: https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals
- Finance: https://huggingface.co/datasets/vidore/vidore_v3_finance_en
- TechSlides: https://huggingface.co/datasets/Ahren09/REAL-MM-RAG_TechSlides

Obtain these resources under their publishers' terms. For the online code, convert
the corpus to a JSON list of pages. Each page needs a stable string `id`, extracted
text in `content`, and an accessible local `image_path`. Preserve the page IDs
needed by the question panels. The full raw-to-corpus conversion and original
corpus snapshots are not included; this is a prerequisite for fresh online runs.

Set `CHART_AO_CORPUS_DIR_TECHSLIDES`, `CHART_AO_CORPUS_DIR_FINANCE_EN`, and
`CHART_AO_CORPUS_DIR_PHARMACEUTICALS` to the directories containing `corpus.json`.
Expected page counts are 1,963, 2,942 and 2,313, respectively.

Embedding weights and default directory names:

| Backend | Default directory under `models/` | Third-party model |
|---|---|---|
| jina_nano | jinaai--jina-embeddings-v5-omni-nano | https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano |
| jina_small | jinaai--jina-embeddings-v5-omni-small | https://huggingface.co/jinaai/jina-embeddings-v5-omni-small |
| qwen3_vl_2b | Qwen3-VL-Embedding-2B | https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B |

Override the weight root with `CHART_EMBED_MODEL_ROOT` or set the individual
`CHART_EMBED_MODEL_DIR_<BACKEND>` variables. The original index preparation
settings are retained, including chunk overlap; do not change them when comparing
with recorded measurements.

Build all 12 text and 3 image indexes for one dataset:

```bash
DATASET=techslides DEVICE=cuda bash scripts/build_all_indexes.sh
```

Use the same command with `DATASET=finance_en` or `DATASET=pharmaceuticals`.
The helper uses the same default index prefixes as the search code; optional
`CHART_INDEX_PREFIX_<DATASET>` overrides must agree in both steps. For chunks
64, 128 and 256, the text index name includes `_c64`, `_c128` or `_c256`; chunk
512 and the image indexes use the base prefix. The wrapper prepares indexes
only; it does not perform a search or invoke the judge.

Validate prepared data and indexes, then run a search:

```bash
DATASET=techslides bash scripts/run.sh --validate-only
DATASET=techslides POLICIES=jit SEEDS=20 STEPS=25 bash scripts/run.sh
```

An empty `POLICIES` runs all five methods. `SEEDS` controls repetitions and `STEPS`
counts decisions after the five initial observations. `scripts/run_search.sh`
launches the frozen protocol on a configured Linux host. Model calls can incur
charges. The validation step needs the corpus and Elasticsearch but does not
invoke the judge.

## 🔁 Reproducibility

Historical result records use `jit_no_rules` for the selector presented as CHART.
In the final source entry point it is named `jit`. The historical rule-augmented
`jit` is not an additional method in the five-method main comparison. The legacy
field `mean_jev_support` contains the composite RDS reward in this entry point. The
`scales` metadata now names the choices actually defined in `rds_reward.py`; the
old configuration labels remain under `historical_metadata_scale_labels` for
provenance. This documentation correction does not alter the judge implementation
or checkpoint records.
See `results/PROVENANCE.json` for the mapping used in the exported records.

The retained LLM baseline prompt includes historical pharmaceuticals/support
wording. Its numerical feedback is the same composite RDS as the other policies.
Prompts were not retuned when assembling this supplementary archive. Changing
prompts or judge settings defines a different experiment.

## 🗺️ Code map

```text
chart/
├── pipeline/             Search entry points, strategies, and RDS reward
├── controllers/          LLM and baseline controllers
├── environment/          Dataset and evaluation runner
├── memory/               Trial memory
├── rag_pipeline/         Retrieval and model clients
└── judge_client.py       Judge API adapters
scripts/
├── run.sh                Configurable search
├── run_search.sh         Frozen-protocol search
├── build_all_indexes.sh  Prepare the 15 indexes for a dataset
├── build_ao_dataset_index.py
└── verify_results.py     Verify recorded checkpoint statistics
configs/definitive_runs.json
datasets/ao_ready_v1_subsets/
results/                  Recorded checkpoints, summaries, and provenance
assets/                   Framework, results, and demo media
```

## 📜 License

Code is released under the [MIT License](LICENSE). Dataset and model terms are set by their publishers.
