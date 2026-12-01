"""Load the WildTrace-SFT evaluation set."""

from datasets import load_dataset

DOMAINS = ("Math", "Code", "IF", "QA")


def load_benchmark(dataset_path, domains=DOMAINS):
    """Load all WildTrace-SFT examples from each domain."""
    examples = []
    for domain in domains:
        dataset = load_dataset(dataset_path, name=domain, split="train")
        for row in dataset:
            examples.append(
                {
                    "domain": domain,
                    "membership_label": row["membership_label"],
                    "messages": row["messages"],
                }
            )
    return examples
