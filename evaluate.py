"""Evaluate perplexity and Min-K% on WildTrace-SFT."""

import argparse
import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset.load_dataset import DOMAINS, load_benchmark
from method.likelihood import METHODS, score_likelihood

DIRECTIONS = {"perplexity": -1, "min_k": 1}


def metrics(labels, scores, target_fpr):
    auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    return auc, max(t for f, t in zip(fpr, tpr) if f <= target_fpr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="SUSTech/Oracle-SFT")
    parser.add_argument("--dataset_path", default="SUSTech/WildTrace-SFT")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--min_k_ratio", type=float, default=0.2)
    parser.add_argument("--target_fpr", type=float, default=0.05)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    examples = load_benchmark(args.dataset_path, domains=args.domains)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    score_path = args.output_dir / "scores.jsonl"
    groups = {}
    with score_path.open("w", encoding="utf-8") as output:
        for example, scores in zip(
            examples,
            score_likelihood(
                examples,
                model,
                tokenizer,
                args.methods,
                args.min_k_ratio,
            ),
        ):
            domain = example["domain"]
            label = example["membership_label"]
            output.write(
                json.dumps({"domain": domain, "membership_label": label, **scores})
                + "\n"
            )
            for method, value in scores.items():
                group = groups.setdefault(
                    (domain, method), {"labels": [], "scores": []}
                )
                group["labels"].append(label)
                group["scores"].append(value * DIRECTIONS[method])

    csv_path = args.output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["domain", "method", "samples", "auc", "tpr_at_fpr", "target_fpr"]
        )
        for (domain, method), group in groups.items():
            auc, tpr = metrics(group["labels"], group["scores"], args.target_fpr)
            writer.writerow(
                [domain, method, len(group["scores"]), auc, tpr, args.target_fpr]
            )
            print(
                f"{domain} {method}: AUC={auc:.4f}, TPR@{args.target_fpr:.0%}FPR={tpr:.4f}"
            )

    print(f"Scores: {score_path}\nMetrics: {csv_path}")


if __name__ == "__main__":
    main()
