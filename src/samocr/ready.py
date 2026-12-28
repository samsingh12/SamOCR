"""Trained networks made ready for reading: the same answers with less work."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def ready(net: nn.Module) -> nn.Module:
    """The network for use only, no longer for training: each batch norm behind a convolution is worked into it, and on a processor its
    convolutions see the channels of a point side by side. The answers stay the same but for rounding."""
    net.eval()
    for part in list(net.modules()):
        if isinstance(part, nn.Sequential):
            for i in range(len(part) - 1):
                if isinstance(part[i], nn.Conv2d) and isinstance(part[i + 1], nn.BatchNorm2d):
                    part[i], part[i + 1] = fuse_conv_bn_eval(part[i], part[i + 1]), nn.Identity()
    first = next(net.parameters(), None)
    return net.to(memory_format=torch.channels_last) if first is not None and first.device.type == "cpu" else net
