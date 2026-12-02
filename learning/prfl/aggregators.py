from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class AggregationResult:
    update: torch.Tensor
    selected_positions: np.ndarray
    scores: np.ndarray | None


def _trimmed_mean(updates: torch.Tensor, trim_ratio: float) -> torch.Tensor:
    n = updates.shape[0]
    trim = int(np.floor(trim_ratio * n))
    if trim == 0:
        return updates.mean(dim=0)
    if 2 * trim >= n:
        raise ValueError("trim_ratio removes all updates")
    return torch.sort(updates, dim=0).values[trim : n - trim].mean(dim=0)


def _krum_scores(updates: torch.Tensor, f: int) -> torch.Tensor:
    n = updates.shape[0]
    if n <= 2 * f + 2:
        raise ValueError(f"Krum requires n > 2f + 2, got n={n}, f={f}")
    distances = torch.cdist(updates, updates, p=2).pow(2)
    neighbour_count = n - f - 2
    sorted_distances = torch.sort(distances, dim=1).values[:, 1 : neighbour_count + 1]
    return sorted_distances.sum(dim=1)


def _multi_krum(updates: torch.Tensor, f: int, count: int | None = None) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    scores = _krum_scores(updates, f)
    max_count = updates.shape[0] - f - 2
    count = max_count if count is None else min(count, max_count)
    selected = torch.argsort(scores)[:count]
    return updates[selected].mean(dim=0), selected.cpu().numpy(), scores.cpu().numpy()


def _bulyan(updates: torch.Tensor, f: int) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    n = updates.shape[0]
    if n < 4 * f + 3:
        raise ValueError(f"Bulyan requires n >= 4f + 3, got n={n}, f={f}")
    # Candidate selection follows Multi-Krum on the full client set.
    # The n-2f lowest Krum-score updates form the Bulyan candidate set.
    scores = _krum_scores(updates, f)
    target = n - 2 * f
    selected_tensor = torch.argsort(scores)[:target]
    candidate = updates[selected_tensor]
    # Bulyan's second stage removes the f largest and f smallest values
    # coordinate-wise from the candidate set.
    sorted_values = torch.sort(candidate, dim=0).values
    result = sorted_values[f : target - f].mean(dim=0)
    return result, selected_tensor.cpu().numpy(), scores.cpu().numpy()


def _fltrust(updates: torch.Tensor, guide: torch.Tensor) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    guide_norm = guide.norm().clamp_min(1e-12)
    update_norms = updates.norm(dim=1).clamp_min(1e-12)
    cosine = torch.mv(updates, guide) / (update_norms * guide_norm)
    trust = torch.clamp(cosine, min=0.0)
    if trust.sum() <= 1e-12:
        return updates.mean(dim=0), np.arange(updates.shape[0]), trust.cpu().numpy()
    scaled = updates * (guide_norm / update_norms)[:, None]
    result = (scaled * trust[:, None]).sum(dim=0) / trust.sum()
    return result, np.flatnonzero(trust.cpu().numpy() > 0), trust.cpu().numpy()


def aggregate_updates(
    method: str,
    updates: torch.Tensor,
    guide: torch.Tensor | None,
    selected_count: int,
    malicious_estimate: int,
    trim_ratio: float,
    seed: int,
) -> AggregationResult:
    method = method.lower()
    n = updates.shape[0]
    all_positions = np.arange(n)

    if method in {"fedavg", "prfl_all"}:
        return AggregationResult(updates.mean(dim=0), all_positions, None)
    if method == "median":
        return AggregationResult(updates.median(dim=0).values, all_positions, None)
    if method == "trimmed_mean":
        return AggregationResult(_trimmed_mean(updates, trim_ratio), all_positions, None)
    if method == "krum":
        scores = _krum_scores(updates, malicious_estimate)
        selected = int(torch.argmin(scores).item())
        return AggregationResult(updates[selected], np.asarray([selected]), scores.cpu().numpy())
    if method == "multi_krum":
        update, selected, scores = _multi_krum(updates, malicious_estimate, selected_count)
        return AggregationResult(update, selected, scores)
    if method == "bulyan":
        update, selected, scores = _bulyan(updates, malicious_estimate)
        return AggregationResult(update, selected, scores)
    if method == "fltrust":
        if guide is None:
            raise ValueError("FLTrust requires a guiding update")
        update, selected, scores = _fltrust(updates, guide)
        return AggregationResult(update, selected, scores)

    if method in {"prfl", "prfl_plain_score", "prfl_nosa", "prfl_random_guide", "prfl_biased_guide"}:
        if guide is None:
            raise ValueError(f"{method} requires a guiding update")
        squared_distances = torch.sum((updates - guide[None, :]) ** 2, dim=1)
        if method == "prfl_plain_score":
            score = squared_distances
        else:
            rng = np.random.default_rng(seed)
            alpha_beta = float(rng.uniform(0.5, 2.0) * rng.uniform(0.5, 2.0))
            common_offset = float(rng.normal())
            score = alpha_beta * squared_distances + common_offset
        selected_count = max(1, min(selected_count, n))
        selected = torch.argsort(score)[:selected_count]
        return AggregationResult(updates[selected].mean(dim=0), selected.cpu().numpy(), score.cpu().numpy())

    raise ValueError(f"Unsupported aggregation method: {method}")
