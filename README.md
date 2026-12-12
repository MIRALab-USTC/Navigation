<div align="center">

# Following the Navigation: Enhancing Small Language Models Contextual Reasoning with LLM Guidance

*Navigation is a training-free framework that improves contextual reasoning in small language models through reusable LLM-derived guidance.*

<img src="assets/framework.png" width="100%" alt="Navigation framework">

<a href="https://openreview.net/pdf?id=R8A12kykPG"><img src="https://img.shields.io/badge/PAPER-ICLR%202026-b31b1b?style=for-the-badge" alt="Paper: ICLR 2026"></a>
<a href="https://github.com/MIRALab-USTC/Navigation"><img src="https://img.shields.io/badge/CODE-NAVIGATION-111111?style=for-the-badge&logo=github" alt="Code: Navigation"></a>

</div>

## Overview

Navigation improves the contextual reasoning of small language models (SLMs) without additional training. It distills LLM-derived contextual-processing expertise into generalizable Navigation templates, stores them in a scalable database, and guides SLMs through Generation, Utilization, and Update to locate and process critical information in complex contexts.

This repository provides the complete workflow. An API-based LLM generates and updates templates, a local embedding model retrieves them, and a local SLM produces answers using the retrieved guidance.

## Installation

```bash
conda env create -f environment.yml
conda activate navigation
```

The environment includes Python 3.10, PyTorch, Transformers, vLLM, OpenAI, PyYAML, and tqdm.

## Quick Start

Place the local models under `models/slm/` and `models/embedding/`, and prepare the datasets under `data/<DATASET>/`.

The following model paths are examples only; other local models can be used by updating the corresponding paths and settings.

```text
models/slm/Llama-3.2-3B-Instruct/
models/embedding/e5_mistral-7b-instruct/
```

Create or edit `.env` in the repository root:

```dotenv
LLM_API_URL=your-base-url
LLM_API_KEY=your-api-key
LLM_MODEL=your-model-name
```

Set the model paths, GPU IDs, and example limit at the top of `scripts/strategyqa/navigation.sh`, then run:

```bash
bash scripts/strategyqa/navigation.sh
```

For a short run, set `NUM_EXAMPLES=5`. Use a new run for an independent database; existing run directories are not shared or overwritten.

## Outputs

Each run writes an isolated database, result directory, and log:

```text
navigation_db/<DATASET>/runs/<RUN_ID>/
results/<DATASET>/<SLM>/navigation/<RUN_ID>/
logs/<DATASET>/<SLM>/navigation/<RUN_ID>.log
```

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{
  ni2026following,
  title={Following the Navigation: Enhancing Small Language Models Contextual Reasoning with {LLM} Guidance},
  author={Xiaoqi Ni and Jie Wang and Lin Yang and Yiyang Lu and Hanzhu Chen and Rui Liu and Jianye HAO},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=R8A12kykPG}
}
```