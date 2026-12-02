# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from model import RestructChannel, ResBlock, DecodeBlock


class ImageOnlyBlock(nn.Module):


    def __init__(self, ch, Down=False):
        super().__init__()
        self.Down = Down
        self.pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        if Down:
            self.downblock_p = nn.Conv2d(ch // 2, ch, 4, 2, 1)
            self.downblock_e = nn.Conv2d(ch // 2, ch, 4, 2, 1)

    def forward(self, x, e):
        if self.Down:
            x = self.downblock_p(x)
            e = self.downblock_e(e)
        x = self.pres(x)
        return x, e


class ModelDecoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        ch = 64
        self.reconstruct_p = RestructChannel(3, ch)
        self.reconstruct_e = RestructChannel(6, ch)
        self.EncodeBlocks = nn.ModuleList()
        self.DecodeBlocks = nn.ModuleList()
        for i in range(3):
            self.EncodeBlocks.append(ImageOnlyBlock(ch * (2 ** i), Down=(i > 0)))
            self.DecodeBlocks.append(DecodeBlock(ch * (2 ** i), Up=(i > 0)))

        self.bottem_p = nn.Sequential(ResBlock(ch * 4), ResBlock(ch * 4))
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

        # bottleneck: image single-path, event passed through
        xf = self.bottem_p(xf)

        for i in range(2, -1, -1):
            xf, ef = self.DecodeBlocks[i](
                torch.cat([xf, xc[i]], dim=1),
                torch.cat([ef, ec[i]], dim=1),
            )

        out = self.f2p(xf) + x
        return out


if __name__ == '__main__':
    from thop import profile

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = ModelDecoderOnly().to(device)
    x = torch.randn(1, 3, 256, 256).to(device)
    e = torch.randn(1, 6, 256, 256).to(device)
    flops, params = profile(net, (x, e))
    print('params: %.3f M' % (params / 1e6))
    print('flops: %.3f G' % (flops / 1e9))
