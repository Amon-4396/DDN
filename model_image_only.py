# -*- coding: utf-8 -*-
"""Ablation variant: image-only single-path network (no dual-path encoder/decoder).

Corresponds to Table 3 first row: dual-path encoder = no, dual-path decoder = no.
A single-path U-Net whose blocks are two ResBlocks + self-attention, taking only
the blurry image (no events). Depth and channel counts (64/128/256) match the
full model.
"""
import torch
import torch.nn as nn
from Transformer import SelfTransformer


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.cv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 'same'), nn.ReLU(inplace=False),
            nn.Conv2d(ch, ch, 3, 1, 'same')
        )
        self.indentity = nn.Conv2d(ch, ch, 1, 1, 'same')

    def forward(self, x):
        return self.indentity(x) + self.cv(x)


class RestructChannel(nn.Module):
    def __init__(self, inch, outch):
        super().__init__()
        self.cv = nn.Sequential(
            nn.Conv2d(inch, outch, 3, 1, 'same'), nn.PReLU(),
            nn.Conv2d(outch, outch, 3, 1, 'same')
        )

    def forward(self, x):
        return self.cv(x)


class LatentBlock(nn.Module):
    """Single-path block: two ResBlocks + self-attention."""

    def __init__(self, ch):
        super().__init__()
        self.Pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.attention = SelfTransformer(ch)

    def forward(self, x):
        xf = self.Pres(x)
        xf = self.attention(xf)
        return xf


class EncodeBlock(nn.Module):
    def __init__(self, ch, Down=False, layer=0):
        super().__init__()
        self.Down = Down
        self.block = LatentBlock(ch)
        if Down:
            self.downblock_p = nn.Conv2d(ch // 2, ch, 4, 2, 1)

    def forward(self, x):
        if self.Down:
            x = self.downblock_p(x)
        x = self.block(x)
        return x


class DecodeBlock(nn.Module):
    def __init__(self, ch, Up=False, Cat=True, layer=0):
        super().__init__()
        self.Up = Up
        self.Cat = Cat
        self.block = LatentBlock(ch)
        if Up:
            self.upblock_p = nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2, bias=True)
        if Cat:
            self.fuse = nn.Conv2d(ch * 2, ch, 3, 1, 'same')

    def forward(self, x):
        if self.Cat:
            x = self.fuse(x)
        x = self.block(x)
        if self.Up:
            x = self.upblock_p(x)
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        ch = 64
        self.reconstruct_p = RestructChannel(3, ch)
        self.EncodeBlocks = nn.ModuleList()
        self.DecodeBlocks = nn.ModuleList()
        for i in range(3):
            self.EncodeBlocks.append(EncodeBlock(ch * (2 ** i), Down=(i > 0)))
            self.DecodeBlocks.append(DecodeBlock(ch * (2 ** i), Up=(i > 0)))
        self.bottem = LatentBlock(ch * 4)
        self.f2p = nn.Conv2d(ch, 3, 3, 1, 'same')

    def forward(self, x):
        xf = self.reconstruct_p(x)

        xc = []
        for i in range(3):
            xf = self.EncodeBlocks[i](xf)
            xc.append(xf)

        xf = self.bottem(xf)

        for i in range(2, -1, -1):
            xf = self.DecodeBlocks[i](torch.cat([xf, xc[i]], dim=1))

        out = self.f2p(xf) + x
        return out


if __name__ == '__main__':
    from thop import profile

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Model().to(device)
    x = torch.randn(1, 3, 256, 256).to(device)
    flops, params = profile(net, (x,))
    print('params: %.3f M' % (params / 1e6))
    print('flops: %.3f G' % (flops / 1e9))
