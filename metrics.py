# -*- coding: utf-8 -*-
"""PSNR / SSIM evaluation metrics (single-image and batch variants).

Images are expected in [0, 1] (data_range=1).
"""
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def psnr_single(img1, img2):
    """PSNR for a single image [C, H, W] in [0, 1]."""
    a = img1.cpu().numpy().astype(float).transpose(1, 2, 0)
    b = img2.cpu().numpy().astype(float).transpose(1, 2, 0)
    return _psnr(a, b, data_range=1)


def ssim_single(img1, img2):
    """SSIM for a single image [C, H, W] in [0, 1]."""
    a = img1.cpu().numpy().transpose(1, 2, 0)
    b = img2.cpu().numpy().transpose(1, 2, 0)
    return _ssim(a, b, multichannel=True)


def psnr_batch(img1, img2):
    """PSNR for a batch [B, C, H, W] in [0, 1]; returns a list of length B."""
    out = []
    for i in range(img1.shape[0]):
        a = img1[i].detach().cpu().numpy().astype(float).transpose(1, 2, 0)
        b = img2[i].detach().cpu().numpy().astype(float).transpose(1, 2, 0)
        out.append(_psnr(a, b, data_range=1))
    return out


def ssim_batch(img1, img2):
    """SSIM for a batch [B, C, H, W] in [0, 1]; returns a list of length B."""
    out = []
    for i in range(img1.shape[0]):
        a = img1[i].detach().cpu().numpy().transpose(1, 2, 0)
        b = img2[i].detach().cpu().numpy().transpose(1, 2, 0)
        out.append(_ssim(a, b, multichannel=True))
    return out
