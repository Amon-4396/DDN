# -*- coding: utf-8 -*-
"""Ablation variant: events in encoder only.

Corresponds to Table 3 second row: dual-path encoder = yes, dual-path decoder = no.
- Encoder + bottleneck: same dual-path ESIR as the full DDN, events participate normally;
- Decoder: single path (self-attention), no events, image-branch skip connections only.

Depth and channel counts (64/128/256) match the full model.
"""
import torch
import torch.nn as nn
from model import RestructChannel, ResBlock, LatentBlock, EncodeBlock
from Transformer import SelfTransformer


class LatentBlockSingle(nn.Module):
    """Single-path image block: two ResBlocks + self-attention."""

    def __init__(self, ch):
        super().__init__()
        self.pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.attention = SelfTransformer(ch)

    def forward(self, x):
        xf = self.pres(x)
        xf = self.attention(xf)
        return xf


class DecodeBlockSingle(nn.Module):
    def __init__(self, ch, Up=False):
        super().__init__()
        self.Up = Up
        self.fuse = nn.Conv2d(ch * 2, ch, 3, 1, 'same')
        self.block = LatentBlockSingle(ch)
        if Up:
            self.upblock_p = nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2, bias=True)

    def forward(self, x):
        x = self.fuse(x)
        x = self.block(x)
        if self.Up:
            x = self.upblock_p(x)
        return x


class ModelEncoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        ch = 64
        self.reconstruct_p = RestructChannel(3, ch)
        self.reconstruct_e = RestructChannel(6, ch)
        self.EncodeBlocks = nn.ModuleList()
        self.DecodeBlocks = nn.ModuleList()
        for i in range(3):
            self.EncodeBlocks.append(EncodeBlock(ch * (2 ** i), Down=(i > 0)))
            self.DecodeBlocks.append(DecodeBlockSingle(ch * (2 ** i), Up=(i > 0)))
        self.bottem = LatentBlock(ch * 4)
        self.f2p = nn.Conv2d(ch, 3, 3, 1, 'same')

    def forward(self, x, e):
        xf = self.reconstruct_p(x)
        ef = self.reconstruct_e(e)

        xc = []
        for i in range(3):
            xf, ef = self.EncodeBlocks[i](xf, ef)
            xc.append(xf)

        # events participate at the deepest encoder level and are dropped before the decoder
        xf, ef = self.bottem(xf, ef)

        for i in range(2, -1, -1):
            xf = self.DecodeBlocks[i](torch.cat([xf, xc[i]], dim=1))

        out = self.f2p(xf) + x
        return out


if __name__ == '__main__':
    from thop import profile

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = ModelEncoderOnly().to(device)
    x = torch.randn(1, 3, 256, 256).to(device)
    e = torch.randn(1, 6, 256, 256).to(device)
    flops, params = profile(net, (x, e))
    print('params: %.3f M' % (params / 1e6))
    print('flops: %.3f G' % (flops / 1e9))
