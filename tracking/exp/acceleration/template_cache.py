"""Cache template tokens between frames and update graph buffers on reinitialization."""

from collections.abc import Callable

import torch

from .cuda_graph import CUDAGraphRunner


class TemplateCache:
    def __init__(self, enabled: bool, graph: CUDAGraphRunner | None = None) -> None:
        self.enabled = enabled or graph is not None
        self.graph = graph
        self._image: torch.Tensor | None = None
        self._tokens: torch.Tensor | None = None

    def reset(self, image: torch.Tensor, encode: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """Call under the engine's inference precision context."""
        self._image = image
        self._tokens = encode(image) if self.enabled else None
        if self.graph is not None and self._tokens is not None:
            self.graph.update_template(self._tokens)

    def tokens(self, encode: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        if self._image is None:
            raise RuntimeError("Initialize a template before tracking")
        return self._tokens if self._tokens is not None else encode(self._image)
