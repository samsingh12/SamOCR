import torch
from torch import nn

from samocr.detector import LineDetector
from samocr.ready import ready
from samocr.recognizer import LineRecognizer
from samocr.roles import RoleNet


def trained(net: nn.Module) -> nn.Module:
    """A network whose norms have seen something, so that folding them in changes the weights."""
    for part in net.modules():
        if isinstance(part, nn.BatchNorm2d):
            nn.init.uniform_(part.weight, 0.5, 1.5)
            nn.init.normal_(part.bias, 0, 0.2)
            nn.init.normal_(part.running_mean, 0, 0.3)
            nn.init.uniform_(part.running_var, 0.5, 2)
    return net.eval()


def test_ready_networks_give_the_same_answers():
    torch.manual_seed(1)
    cases = [(LineDetector(16, 1), (torch.rand(1, 1, 96, 64),)),
             (RoleNet((8, 16, 16), 5, 2, attend=0), (torch.rand(1, 2, 64, 48),)),
             (LineRecognizer(30, 40, 1, 2, channels=(8, 16, 16)), (torch.rand(3, 1, 40, 96), torch.tensor([96, 60, 30]))),
             (LineRecognizer(30, 40, 1, 2, channels=(8, 16, 16), block="thin"), (torch.rand(3, 1, 40, 96), torch.tensor([96, 60, 30])))]
    with torch.no_grad():
        for net, given in cases:
            before = trained(net)(*given)
            quick = ready(net)
            after = quick(*given)
            assert not any(isinstance(part, nn.BatchNorm2d) for part in quick.modules()), type(net).__name__
            for a, b in zip(*(v if isinstance(v, tuple) else (v,) for v in (before, after))):
                assert torch.allclose(a.float(), b.float(), atol=1e-4), type(net).__name__
