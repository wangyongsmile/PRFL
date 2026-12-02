from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass(frozen=True)
class TensorMeta:
    key: str
    shape: torch.Size
    numel: int
    dtype: torch.dtype


class StateVectorizer:
    """Maps floating-point model state entries to one reproducible vector.

    The original implementation always copied model states to CPU when
    creating update vectors. That forced a GPU-to-CPU synchronization for
    every client. This version keeps vectors on the source device unless a
    target device is explicitly requested.
    """

    def __init__(self, reference_state: Mapping[str, torch.Tensor]) -> None:
        self.meta: list[TensorMeta] = []
        for key, value in reference_state.items():
            if torch.is_floating_point(value):
                self.meta.append(TensorMeta(key, value.shape, value.numel(), value.dtype))
        self.dimension = sum(item.numel for item in self.meta)

    def state_to_vector(
        self,
        state: Mapping[str, torch.Tensor],
        target_device: torch.device | str | None = None,
    ) -> torch.Tensor:
        parts = [state[item.key].detach().reshape(-1).float() for item in self.meta]
        vector = torch.cat(parts)
        return vector if target_device is None else vector.to(target_device)

    def delta_to_vector(
        self,
        local_state: Mapping[str, torch.Tensor],
        global_state: Mapping[str, torch.Tensor],
        target_device: torch.device | str | None = None,
    ) -> torch.Tensor:
        parts = [
            (local_state[item.key].detach().float() - global_state[item.key].detach().float()).reshape(-1)
            for item in self.meta
        ]
        vector = torch.cat(parts)
        return vector if target_device is None else vector.to(target_device)

    def vector_to_delta(self, vector: torch.Tensor) -> dict[str, torch.Tensor]:
        if vector.numel() != self.dimension:
            raise ValueError(f"Vector dimension {vector.numel()} != expected {self.dimension}")
        vector = vector.detach()
        result: dict[str, torch.Tensor] = {}
        start = 0
        for item in self.meta:
            end = start + item.numel
            result[item.key] = vector[start:end].reshape(item.shape).to(dtype=item.dtype)
            start = end
        return result

    def apply_update(
        self,
        global_state: Mapping[str, torch.Tensor],
        update_vector: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        delta = self.vector_to_delta(update_vector)
        new_state = copy.deepcopy(global_state)
        for item in self.meta:
            device = global_state[item.key].device
            new_state[item.key] = global_state[item.key] + delta[item.key].to(device=device, dtype=item.dtype)
        return new_state
