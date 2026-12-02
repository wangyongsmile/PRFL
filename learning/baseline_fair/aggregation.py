"""Connect the paired study to the optional upstream FoundationFL provider."""

from functools import lru_cache

import numpy as np
import torch

from prfl.aggregators import AggregationResult, aggregate_updates


@lru_cache(maxsize=1)
def foundation_class():
    try:
        from aggregators.foundation import FoundationFL
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Set PYTHONPATH to the FoundationFL checkout documented in "
            "learning/README.md, or use --methods to select the built-in methods."
        ) from exc
    return FoundationFL


def baseline_aggregate_updates(method, updates, guide, selected_count, malicious_estimate, trim_ratio, seed):
    if method != "foundationfl":
        return aggregate_updates(method, updates, guide, selected_count, malicious_estimate, trim_ratio, seed)

    clients = list(updates.unbind())
    trim = int(malicious_estimate)
    provider = foundation_class()(base_aggregator="trimmed_mean", b=trim, num_synthetic=None)
    generated = provider.generate_synthetic_updates(clients)
    augmented = torch.stack(clients + generated)
    if trim < 0 or 2 * trim >= len(augmented):
        raise ValueError("The augmented cohort must contain more than twice the trim count.")
    ordered = augmented.sort(dim=0).values
    mean = ordered[trim : len(augmented) - trim].mean(dim=0)
    return AggregationResult(mean, np.arange(len(clients), dtype=np.int64), None)
