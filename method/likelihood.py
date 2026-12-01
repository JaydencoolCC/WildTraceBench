"""Perplexity and Min-K% scores for WildTrace examples."""

import math

import torch
from tqdm import tqdm

METHODS = ("perplexity", "min_k")


def token_logprobs(model, tokenizer, messages, chunk_size=64):
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    input_ids = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(model.device)
    labels = input_ids[:, 1:]
    scores = []
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[
            :, :-1
        ]
        for start in range(0, hidden.shape[1], chunk_size):
            end = min(start + chunk_size, hidden.shape[1])
            logits = model.lm_head(hidden[:, start:end])
            logprobs = torch.log_softmax(logits.float(), dim=-1)
            chunk_labels = labels[:, start:end].to(logprobs.device)
            scores.extend(
                logprobs.gather(-1, chunk_labels.unsqueeze(-1)).flatten().cpu().tolist()
            )
    return scores


def score_likelihood(examples, model, tokenizer, methods, min_k_ratio):
    for example in tqdm(examples, desc="Likelihood"):
        logprobs = token_logprobs(
            model,
            tokenizer,
            example["messages"],
        )
        result = {}
        if "perplexity" in methods:
            result["perplexity"] = math.exp(-sum(logprobs) / len(logprobs))
        if "min_k" in methods:
            k = max(1, int(len(logprobs) * min_k_ratio))
            result["min_k"] = sum(sorted(logprobs)[:k]) / k
        yield result
