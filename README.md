# WildTrace: Evaluating Training Data Detection in Realistic Large-Scale LLM Post-Training

This repository provides the evaluation code for [WildTrace](https://arxiv.org/abs/2610.16152).

## Overview

WildTrace provides benchmark datasets and target models for evaluating training data detection in large-scale LLM post-training. Models and datasets are available in the [WildTrace collection](https://huggingface.co/collections/SUSTech/wildtrace).

## Quick Start

**1. Installation**

```bash
pip install -r requirements.txt
```

**2. Evaluation**

```bash
python evaluate.py
```

The model and dataset are downloaded from Hugging Face on the first run. All examples are evaluated, and results are saved to `results/scores.jsonl` and `results/metrics.csv`.

## Citation

```bibtex
@article{zhang2026wildtrace,
  title={WildTrace: Evaluating Training Data Detection in Realistic Large-Scale LLM Post-Training},
  author={Hengxiang Zhang and Junxian Liu and Hongxin Wei},
  journal={arXiv preprint arXiv:2610.16152},
  year={2026},
  url={https://arxiv.org/abs/2610.16152}
}
```
