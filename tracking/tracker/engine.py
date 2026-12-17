"""Core TrackingEngine orchestrating runtime policy, CUDA Graph, delta_t sensor, and OcclusionGuard."""

import logging
import time
from typing import Optional, Sequence

import numpy as np
import torch

from trackingmamba.config.loader import AppConfig
from trackingmamba.exp.acceleration.cuda_graph import CUDAGraphRunner
from trackingmamba.exp.acceleration.precision import RuntimePolicy, apply_runtime_policy, resolve_runtime_policy
from trackingmamba.exp.acceleration.template_cache import TemplateCache
from trackingmamba.exp.occlusion.guard import OcclusionGuard
from trackingmamba.inference.runtime import amp_autocast, select_device
from trackingmamba.models.tracking_mamba import TrackingMamba, build_tracking_mamba
from trackingmamba.processing.postprocessor import CenterPostprocessor
from trackingmamba.processing.preprocessor import ImagePreprocessor, sample_target
from trackingmamba.tracker.result import StageTimings, TrackResult

logger = logging.getLogger(__name__)


class TrackingEngine:
    """Vision Mamba tracker with CUDA Graph replay, template caching, delta_t monitoring and occlusion recovery."""

    def __init__(self, config: AppConfig, device: Optional[torch.device] = None) -> None:
        self.config = config
        self.device = device or select_device(config.runtime.device)
        self.policy: RuntimePolicy = resolve_runtime_policy(self.device, config.runtime.precision)
        apply_runtime_policy(self.policy)

        self.model: TrackingMamba = build_tracking_mamba(config, self.device, load_weights=True)
        self.num_params = sum(p.numel() for p in self.model.parameters())

        self.preprocessor = ImagePreprocessor(
            mean=config.tracker.mean,
            std=config.tracker.std,
            device=self.device,
        )
        feat_sz = config.tracker.search_size // config.model.stride
        self.postprocessor = CenterPostprocessor(
            feat_sz=feat_sz,
            search_size=config.tracker.search_size,
            clip_margin=config.tracker.clip_margin,
            device=self.device,
        )

        self._is_cuda = self.device.type == "cuda"
        self._use_z_cache = bool(config.runtime.use_z_cache or config.runtime.use_cuda_graph)
        self._return_dt_stats = bool(config.mamba_sensor.enabled)
        self._graph_runner: Optional[CUDAGraphRunner] = (
            CUDAGraphRunner(
                model=self.model,
                device=self.device,
                policy=self.policy,
                return_dt_stats=self._return_dt_stats,
            )
            if (config.runtime.use_cuda_graph and self._is_cuda)
            else None
        )

        self._use_guard = bool(
            config.mamba_sensor.enabled
            or config.tracker.adaptive_skip.enabled
            or config.tracker.occlusion_guard.enabled
        )
        self._guard: Optional[OcclusionGuard] = (
            OcclusionGuard(
                sensor_cfg=config.mamba_sensor,
                skip_cfg=config.tracker.adaptive_skip,
                guard_cfg=config.tracker.occlusion_guard,
                base_search_factor=config.tracker.search_factor,
                clip_margin=config.tracker.clip_margin,
            )
            if self._use_guard
            else None
        )

        self._template = TemplateCache(self._use_z_cache, self._graph_runner)
        self._state: Optional[list[float]] = None
        self._frame_id: int = 0
        self._last_score: float = 1.0
        self._last_dt_z: float = 0.0
        self._cuda_start = torch.cuda.Event(enable_timing=True) if self._is_cuda else None
        self._cuda_end = torch.cuda.Event(enable_timing=True) if self._is_cuda else None

        logger.info(
            "Runtime policy: %s | GPU=%s (TC=%s, cudnn.bench=%s) | z_cache=%s | cuda_graph=%s | sensor=%s | skip=%s | guard=%s",
            self.policy.precision_label,
            self.policy.short_gpu_name,
            self.policy.has_tensor_cores,
            self.policy.cudnn_benchmark,
            self._use_z_cache,
            self._graph_runner is not None,
            config.mamba_sensor.enabled,
            config.tracker.adaptive_skip.enabled,
            config.tracker.occlusion_guard.enabled,
        )

    @property
    def model_name(self) -> str:
        return self.config.model.name

    @property
    def precision(self) -> str:
        return self.policy.precision_label

    @property
    def cuda_graph_active(self) -> bool:
        return self._graph_runner is not None and not self._graph_runner.failed

    @property
    def graph_capture_count(self) -> int:
        return self._graph_runner.capture_count if self._graph_runner is not None else 0

    @property
    def search_factor(self) -> float:
        return self.config.tracker.search_factor

    @property
    def state(self) -> Optional[list[float]]:
        return list(self._state) if self._state is not None else None

    @property
    def frame_id(self) -> int:
        return self._frame_id

    def _autocast_ctx(self):
        return amp_autocast(self.device, self.policy)

    def initialize(self, frame: np.ndarray, bbox: Sequence[float]) -> None:
        """Initialize or reset the tracker on an RGB frame and target [x, y, w, h] box."""
        if len(bbox) != 4:
            raise ValueError(f"Expected 4-element bbox [x, y, w, h], got {bbox}")
        init_box = [float(v) for v in bbox]
        z_patch, _ = sample_target(
            frame,
            init_box,
            self.config.tracker.template_factor,
            self.config.tracker.template_size,
        )
        with torch.no_grad():
            image = self.preprocessor.process(z_patch)
            with self._autocast_ctx():
                self._template.reset(image, self.model.encode_template)

        self._state = init_box
        self._frame_id = 0
        self._last_score = 1.0
        self._last_dt_z = 0.0
        if self._guard is not None:
            self._guard.reset(init_box)

    def _forward_model(self, search_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        if self._graph_runner is not None:
            return self._graph_runner.run(search_tensor)

        with torch.no_grad(), self._autocast_ctx():
            z_tokens = self._template.tokens(self.model.encode_template)
            return self.model.forward_track(
                z_tokens=z_tokens,
                search=search_tensor,
                return_dt_stats=self._return_dt_stats,
            )

    def track(self, frame: np.ndarray, measure_timing: bool = False) -> TrackResult:
        """Track the target on the next RGB frame and return a TrackResult."""
        if self._state is None:
            raise RuntimeError("TrackingEngine.initialize() must be called before track().")

        img_h, img_w = frame.shape[:2]
        self._frame_id += 1

        # Optional Kalman pre-step (skip decision + progressive search scale)
        crop_state = self._state
        search_scale = self.config.tracker.search_factor
        if self._guard is not None:
            t_guard0 = time.perf_counter() if measure_timing else 0.0
            decision = self._guard.step_pre_inference(self._state, (img_h, img_w))
            if decision.should_skip:
                self._state = decision.predicted_bbox
                post_ms = (time.perf_counter() - t_guard0) * 1000.0 if measure_timing else 0.0
                return TrackResult(
                    bbox=decision.predicted_bbox,
                    score=self._last_score,
                    state=decision.state,
                    skipped=True,
                    dt_z=self._last_dt_z,
                    search_scale=decision.search_scale,
                    timings_ms=StageTimings(pre_ms=0.0, gpu_ms=0.0, post_ms=post_ms) if measure_timing else None,
                    raw_outputs={},
                )
            crop_state = decision.crop_state
            search_scale = decision.search_scale

        # Preprocess search patch (always fixed 256x256 -> CUDA Graph safe for any search_scale)
        t_pre0 = time.perf_counter() if measure_timing else 0.0
        x_patch, resize_factor = sample_target(
            frame,
            crop_state,
            search_scale,
            self.config.tracker.search_size,
        )
        search_tensor = self.preprocessor.process(x_patch)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0 if measure_timing else 0.0

        # Neural forward pass (CUDA Graph or eager)
        if measure_timing and self._is_cuda:
            assert self._cuda_start is not None and self._cuda_end is not None
            self._cuda_start.record()
            out_dict = self._forward_model(search_tensor)
            self._cuda_end.record()
            torch.cuda.synchronize(self.device)
            gpu_ms = float(self._cuda_start.elapsed_time(self._cuda_end))
        elif measure_timing:
            t_gpu0 = time.perf_counter()
            out_dict = self._forward_model(search_tensor)
            gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0
        else:
            out_dict = self._forward_model(search_tensor)
            gpu_ms = 0.0

        # Postprocess + OcclusionGuard / delta_t update (CPU side, outside CUDA Graph)
        t_post0 = time.perf_counter() if measure_timing else 0.0
        decoded = self.postprocessor.decode(
            score_map=out_dict["score_map"],
            size_map=out_dict["size_map"],
            offset_map=out_dict["offset_map"],
            box_head=self.model.box_head,
            prev_state=crop_state,
            resize_factor=resize_factor,
            image_height=img_h,
            image_width=img_w,
        )

        dt_mean = float(out_dict["dt_stats"][0].item()) if "dt_stats" in out_dict else None
        if self._guard is not None:
            gated = self._guard.step_post_inference(
                pred_bbox=decoded.bbox,
                score=decoded.score,
                dt_mean=dt_mean,
                image_shape=(img_h, img_w),
            )
            final_bbox = gated.bbox
            final_state = gated.state
            final_dt_z = gated.dt_z
            final_scale = gated.search_scale
        else:
            final_bbox = decoded.bbox
            final_state = "TRACK"
            final_dt_z = 0.0
            final_scale = search_scale

        post_ms = (time.perf_counter() - t_post0) * 1000.0 if measure_timing else 0.0
        self._state = final_bbox
        self._last_score = decoded.score
        self._last_dt_z = final_dt_z

        return TrackResult(
            bbox=final_bbox,
            score=decoded.score,
            state=final_state,
            skipped=False,
            dt_z=final_dt_z,
            search_scale=final_scale,
            timings_ms=StageTimings(pre_ms=pre_ms, gpu_ms=gpu_ms, post_ms=post_ms) if measure_timing else None,
            raw_outputs={
                "score_map": out_dict["score_map"],
                "size_map": out_dict["size_map"],
                "offset_map": out_dict["offset_map"],
                "response": decoded.response,
                "response_score": decoded.response_score,
                "dt_mean": dt_mean,
            },
        )
