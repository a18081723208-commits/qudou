import torch
from torch import nn
from torch.nn import functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class ResidualUNet(nn.Module):
    """Three-level U-Net predicting an unconstrained RGB correction."""
    def __init__(self, width=32):
        super().__init__()
        self.encoders = nn.ModuleList([block(3, width), block(width, width*2),
                                       block(width*2, width*4)])
        self.bridge = block(width*4, width*8)
        self.decoders = nn.ModuleList([block(width*12, width*4),
                                      block(width*6, width*2), block(width*3, width)])
        self.head = nn.Conv2d(width, 3, 1)
        # Start near identity while allowing all layers to learn immediately.
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        original = x
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode='replicate')
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.bridge(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return original + self.head(x)[..., :h, :w]
