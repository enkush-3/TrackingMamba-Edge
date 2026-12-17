"""Static-buffer CUDA Graph execution wrapper for batch-size-1 tracking inference."""

import logging
from typing import Optional

import torch

from trackingmamba.exp.acceleration.precision import RuntimePolicy
from trackingmamba.inference.runtime import amp_autocast
from trackingmamba.models.tracking_mamba import TrackingMamba

logger = logging.getLogger(__name__)


class CUDAGraphRunner:
    """Captures and replays TrackingMamba.forward_track with zero-recapture template updates."""

    def __init__(
        self,
        model: TrackingMamba,
        device: torch.device,
        policy: RuntimePolicy,
        return_dt_stats: bool = False,
        warmup_iters: int = 3,
    ) -> None:
        self.model = model
        self.device = device
        self.policy = policy
        self.return_dt_stats = return_dt_stats
        self.warmup_iters = max(2, warmup_iters)

        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._static_z_tokens: Optional[torch.Tensor] = None
        self._static_x: Optional[torch.Tensor] = None
        self._static_outputs: Optional[dict[str, torch.Tensor]] = None
        self._failed: bool = device.type != "cuda"
        self._capture_count: int = 0

    @property
    def is_captured(self) -> bool:
        return self._graph is not None and not self._failed

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def capture_count(self) -> int:
        return self._capture_count

    def _autocast_ctx(self):
        return amp_autocast(self.device, self.policy)

    def update_template(self, z_tokens: torch.Tensor) -> None:
        """Update static template tokens in-place without recapturing when shapes match."""
        z_detached = z_tokens.detach().contiguous()
        if (
            self._static_z_tokens is not None
            and self._static_z_tokens.shape == z_detached.shape
            and self._static_z_tokens.dtype == z_detached.dtype
            and self._static_z_tokens.device == z_detached.device
        ):
            self._static_z_tokens.copy_(z_detached)
            return

        self._static_z_tokens = z_detached.clone()
        self._graph = None
        self._static_outputs = None

    def _capture(self, x_tensor: torch.Tensor) -> None:
        assert self._static_z_tokens is not None, "update_template() must be called before run()."
        self._static_x = x_tensor.detach().contiguous().clone()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            with torch.no_grad(), self._autocast_ctx():
                for _ in range(self.warmup_iters):
                    _ = self.model.forward_track(
                        self._static_z_tokens,
                        self._static_x,
                        return_dt_stats=self.return_dt_stats,
                    )
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.no_grad(), self._autocast_ctx():
                self._static_outputs = self.model.forward_track(
                    self._static_z_tokens,
                    self._static_x,
                    return_dt_stats=self.return_dt_stats,
                )

        self._graph = graph
        self._capture_count += 1
        logger.info(
            "Captured CUDA Graph #%d | z=%s x=%s | dt_sensor=%s | precision=%s",
            self._capture_count,
            tuple(self._static_z_tokens.shape),
            tuple(self._static_x.shape),
            self.return_dt_stats,
            self.policy.precision_label,
        )

    def _run_eager(self, x_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        assert self._static_z_tokens is not None
        with torch.no_grad(), self._autocast_ctx():
            return self.model.forward_track(
                self._static_z_tokens,
                x_tensor,
                return_dt_stats=self.return_dt_stats,
            )

    def run(self, x_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """Copy search tensor into static GPU buffer and replay captured CUDA Graph."""
        if self._failed:
            return self._run_eager(x_tensor)

        shape_changed = (
            self._static_x is None
            or self._static_x.shape != x_tensor.shape
            or self._static_x.dtype != x_tensor.dtype
        )
        if self._graph is None or shape_changed:
            try:
                self._capture(x_tensor)
            except Exception as exc:
                logger.warning("CUDA Graph capture failed (%s); falling back to eager mode.", exc)
                self._failed = True
                self._graph = None
                self._static_outputs = None
                return self._run_eager(x_tensor)

        assert self._static_x is not None and self._graph is not None and self._static_outputs is not None
        self._static_x.copy_(x_tensor)
        self._graph.replay()
        return self._static_outputs
