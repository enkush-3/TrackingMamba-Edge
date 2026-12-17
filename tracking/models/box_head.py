"""Center-based bounding box prediction head."""

from typing import Optional

import torch
import torch.nn as nn


def conv_bn_relu(
    in_planes: int,
    out_planes: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    """Standard Conv2d + BatchNorm2d + ReLU block matching legacy head weights."""
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True),
    )


class CenterPredictor(nn.Module):
    """Anchor-free center, offset, and box-size prediction head."""

    def __init__(
        self,
        inplanes: int = 384,
        channel: int = 256,
        feat_sz: int = 16,
        stride: int = 16,
    ) -> None:
        super().__init__()
        self.feat_sz = feat_sz
        self.stride = stride
        self.img_sz = self.feat_sz * self.stride

        # Center heatmap branch
        self.conv1_ctr = conv_bn_relu(inplanes, channel)
        self.conv2_ctr = conv_bn_relu(channel, channel // 2)
        self.conv3_ctr = conv_bn_relu(channel // 2, channel // 4)
        self.conv4_ctr = conv_bn_relu(channel // 4, channel // 8)
        self.conv5_ctr = nn.Conv2d(channel // 8, 1, kernel_size=1)

        # Sub-pixel offset branch
        self.conv1_offset = conv_bn_relu(inplanes, channel)
        self.conv2_offset = conv_bn_relu(channel, channel // 2)
        self.conv3_offset = conv_bn_relu(channel // 2, channel // 4)
        self.conv4_offset = conv_bn_relu(channel // 4, channel // 8)
        self.conv5_offset = nn.Conv2d(channel // 8, 2, kernel_size=1)

        # Width / height regression branch
        self.conv1_size = conv_bn_relu(inplanes, channel)
        self.conv2_size = conv_bn_relu(channel, channel // 2)
        self.conv3_size = conv_bn_relu(channel // 2, channel // 4)
        self.conv4_size = conv_bn_relu(channel // 4, channel // 8)
        self.conv5_size = nn.Conv2d(channel // 8, 2, kernel_size=1)

        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(
        self,
        x: torch.Tensor,
        gt_score_map: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute score, size, and offset maps along with decoded normalized bbox."""
        score_map_ctr, size_map, offset_map = self.get_score_map(x)
        score_for_box = score_map_ctr if gt_score_map is None else gt_score_map.unsqueeze(1)
        bbox = self.cal_bbox(score_for_box, size_map, offset_map)
        return score_map_ctr, bbox, size_map, offset_map

    def cal_bbox(
        self,
        score_map_ctr: torch.Tensor,
        size_map: torch.Tensor,
        offset_map: torch.Tensor,
        return_score: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Decode peak center location, sub-pixel offset, and size into (cx, cy, w, h)."""
        max_score, idx = torch.max(score_map_ctr.flatten(1), dim=1, keepdim=True)
        idx_y = idx // self.feat_sz
        idx_x = idx % self.feat_sz

        gather_idx = idx.unsqueeze(1).expand(idx.shape[0], 2, 1)
        size = size_map.flatten(2).gather(dim=2, index=gather_idx)
        offset = offset_map.flatten(2).gather(dim=2, index=gather_idx).squeeze(-1)

        bbox = torch.cat(
            [
                (idx_x.to(torch.float) + offset[:, :1]) / self.feat_sz,
                (idx_y.to(torch.float) + offset[:, 1:]) / self.feat_sz,
                size.squeeze(-1),
            ],
            dim=1,
        )
        if return_score:
            return bbox, max_score
        return bbox

    def get_score_map(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run center, size, and offset conv towers."""

        def _clamped_sigmoid(tensor: torch.Tensor) -> torch.Tensor:
            return torch.clamp(tensor.sigmoid(), min=1e-4, max=1 - 1e-4)

        x_ctr = self.conv5_ctr(self.conv4_ctr(self.conv3_ctr(self.conv2_ctr(self.conv1_ctr(x)))))
        x_offset = self.conv5_offset(
            self.conv4_offset(self.conv3_offset(self.conv2_offset(self.conv1_offset(x))))
        )
        x_size = self.conv5_size(self.conv4_size(self.conv3_size(self.conv2_size(self.conv1_size(x)))))
        return _clamped_sigmoid(x_ctr), _clamped_sigmoid(x_size), x_offset


def build_box_head(
    head_type: str,
    hidden_dim: int,
    head_channels: int,
    search_size: int,
    stride: int,
) -> CenterPredictor:
    """Build the tracking prediction head."""
    if head_type.upper() != "CENTER":
        raise ValueError(f"Unsupported head_type '{head_type}'. Only 'CENTER' is supported.")
    feat_sz = int(search_size // stride)
    return CenterPredictor(
        inplanes=hidden_dim,
        channel=head_channels,
        feat_sz=feat_sz,
        stride=stride,
    )
