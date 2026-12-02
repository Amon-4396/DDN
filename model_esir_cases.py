# -*- coding: utf-8 -*-
"""The four ESIR ablation cases in Table 4 (reconstructed from docx Fig. 12).

All four cases keep the dual-path encoder + dual-path decoder architecture and only
replace the image-branch fusion inside the ESIR module. The event branch only
extracts features via Eres and does no 3x3 convolution refinement.

- Case 1: softmax(event features) as an attention map, element-wise multiplied with image features;
- Case 2: concat image and event features, then a 3x3 convolution;
- Case 3: standard cross-attention, event as Q, image as K/V;
- Case 4: standard cross-attention, image as Q, event as K/V, added to image features.
"""
import torch
import torch.nn as nn
from model import ResBlock, RestructChannel
from Transformer import CrossAttention


class Case1Block(nn.Module):
    """Case 1: softmax(event) spatial attention map multiplied with image features."""

    def __init__(self, ch):
        super().__init__()
        self.Pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.Eres = nn.Sequential(ResBlock(ch), ResBlock(ch))

    def forward(self, x, e):
        ef = self.Eres(e)
        xf = self.Pres(x)
        amap = torch.softmax(ef.flatten(2), dim=-1).view_as(ef)
        xf = xf * amap
        return xf, ef


class Case2Block(nn.Module):
    """Case 2: concat(image, event) + 3x3 convolution."""

    def __init__(self, ch):
        super().__init__()
        self.Pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.Eres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.fuse = nn.Conv2d(2 * ch, ch, 3, 1, 'same')

    def forward(self, x, e):
        ef = self.Eres(e)
        xf = self.Pres(x)
        xf = self.fuse(torch.cat([xf, ef], dim=1))
        return xf, ef


class Case3Block(nn.Module):
    """Case 3: cross-attention, event as Q, image as K/V."""

    def __init__(self, ch):
        super().__init__()
        self.Pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.Eres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.attention = CrossAttention(ch, num_heads=4, bias=False, down_step=0)

    def forward(self, x, e):
        ef = self.Eres(e)
        xf = self.Pres(x)
        xf = self.attention(ef, xf) + xf   # q=event, k/v=image
        return xf, ef


class Case4Block(nn.Module):
    """Case 4: cross-attention, image as Q, event as K/V, added to image features."""

    def __init__(self, ch):
        super().__init__()
        self.Pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.Eres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.attention = CrossAttention(ch, num_heads=4, bias=False, down_step=0)

    def forward(self, x, e):
        ef = self.Eres(e)
        xf = self.Pres(x)
        xf = self.attention(xf, ef) + xf   # q=image, k/v=event
        return xf, ef


class EncodeBlock(nn.Module):
    def __init__(self, ch, block_cls, Down=False):
        super().__init__()
        self.Down = Down
        self.block = block_cls(ch)
        if Down:
            self.downblock_p = nn.Conv2d(ch // 2, ch, 4, 2, 1)
            self.downblock_e = nn.Conv2d(ch // 2, ch, 4, 2, 1)

    def forward(self, x, e):
        if self.Down:
            x = self.downblock_p(x)
            e = self.downblock_e(e)
        x, e = self.block(x, e)
        return x, e


class DecodeBlock(nn.Module):
    def __init__(self, ch, block_cls, Up=False):
        super().__init__()
        self.Up = Up
        self.fuse = nn.Conv2d(ch * 2, ch, 3, 1, 'same')
        self.fuse2 = nn.Conv2d(ch * 2, ch, 3, 1, 'same')
        self.block = block_cls(ch)
        if Up:
            self.upblock_p = nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2, bias=True)
            self.upblock_e = nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2, bias=True)

    def forward(self, x, e):
        x = self.fuse(x)
        e = self.fuse2(e)
        x, e = self.block(x, e)
        if self.Up:
            x = self.upblock_p(x)
            e = self.upblock_e(e)
        return x, e


class ESIRCaseModel(nn.Module):
    def __init__(self, block_cls):
        super().__init__()
        ch = 64
        self.reconstruct_p = RestructChannel(3, ch)
        self.reconstruct_e = RestructChannel(6, ch)
        self.EncodeBlocks = nn.ModuleList()
        self.DecodeBlocks = nn.ModuleList()
        for i in range(3):
            self.EncodeBlocks.append(EncodeBlock(ch * (2 ** i), block_cls, Down=(i > 0)))
            self.DecodeBlocks.append(DecodeBlock(ch * (2 ** i), block_cls, Up=(i > 0)))
        self.bottem = block_cls(ch * 4)
        self.f2p = nn.Conv2d(ch, 3, 3, 1, 'same')

    def forward(self, x, e):
        xf = self.reconstruct_p(x)
        ef = self.reconstruct_e(e)

        xc = []
        ec = []
        for i in range(3):
            xf, ef = self.EncodeBlocks[i](xf, ef)
            xc.append(xf)
            ec.append(ef)

        xf, ef = self.bottem(xf, ef)

        for i in range(2, -1, -1):
            xf, ef = self.DecodeBlocks[i](torch.cat([xf, xc[i]], dim=1), torch.cat([ef, ec[i]], dim=1))

        out = self.f2p(xf) + x
        return out


def build_case1():
    return ESIRCaseModel(Case1Block)


def build_case2():
    return ESIRCaseModel(Case2Block)


def build_case3():
    return ESIRCaseModel(Case3Block)


def build_case4():
    return ESIRCaseModel(Case4Block)


if __name__ == '__main__':
    from thop import profile

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(1, 3, 256, 256).to(device)
    e = torch.randn(1, 6, 256, 256).to(device)

    for name, builder in [('Case 1', build_case1), ('Case 2', build_case2),
                          ('Case 3', build_case3), ('Case 4', build_case4)]:
        net = builder().to(device)
        flops, params = profile(net, (x, e), verbose=False)
        print(f'{name:8s} params: {params / 1e6:8.3f} M   FLOPs: {flops / 1e9:8.3f} G')
