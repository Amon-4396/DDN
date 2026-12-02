import torch
import torch.nn as nn
from Transformer import CrossTransformer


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


class LatentBlock(nn.Module):       # ESIR
    def __init__(self, ch):
        super().__init__()
        down_step = 0
        if ch == 64:
            down_step = 2
        elif ch == 128:
            down_step = 1
        self.Pres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.Eres = nn.Sequential(ResBlock(ch), ResBlock(ch))
        self.attention = CrossTransformer(ch, down_step=down_step)
        self.econv = nn.Conv2d(2 * ch, ch, 3, 1, 'same')

    def forward(self, x, e):
        e = self.Eres(e)
        xf = self.Pres(x)
        xf = self.attention(e, xf) + xf
        e = self.econv(torch.cat([e, xf], dim=1))
        return xf, e


class EncodeBlock(nn.Module):
    def __init__(self, ch, Down=False, layer=0):
        super().__init__()
        self.Down = Down
        self.block = LatentBlock(ch)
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
    def __init__(self, ch, Up=False, Cat=True, ecat=True, layer=0):
        super().__init__()
        self.Up = Up
        self.Cat = Cat
        self.ecat = ecat
        self.block = LatentBlock(ch)
        if Up:
            self.upblock_p = nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2, bias=True)
            self.upblock_e = nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2, bias=True)
        if Cat:
            self.fuse = nn.Conv2d(ch * 2, ch, 3, 1, 'same')
        if ecat:
            self.fuse2 = nn.Conv2d(ch * 2, ch, 3, 1, 'same')

    def forward(self, x, e):
        if self.Cat:
            x = self.fuse(x)
        if self.ecat:
            e = self.fuse2(e)
        x, e = self.block(x, e)
        if self.Up:
            x = self.upblock_p(x)
            e = self.upblock_e(e)
        return x, e


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        ch = 64
        self.reconstruct_p = RestructChannel(3, ch)
        self.reconstruct_e = RestructChannel(6, ch)
        self.EncodeBlocks = nn.ModuleList()
        self.DecodeBlocks = nn.ModuleList()
        for i in range(3):
            self.EncodeBlocks.append(EncodeBlock(ch * (2 ** i), Down=True if i > 0 else False, layer=i))
            self.DecodeBlocks.append(DecodeBlock(ch * (2 ** i), Up=True if i > 0 else False, layer=i))
        self.bottem = LatentBlock(ch * 4)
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


if __name__ == '__main__':
    from thop import profile

    net = Model().cuda()
    inputs1 = torch.randn(1, 3, 1280, 720).cuda()
    inputs2 = torch.randn(1, 6, 1280, 720).cuda()
    flops, params = profile(net, (inputs1, inputs2))
    print('flops: ' + str(flops/1000**3) + 'G')
    print('params: ' + str(params/1000**2) + 'M')
