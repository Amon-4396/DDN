# -*- coding: utf-8 -*-
"""Ablation training: events in decoder only.

Usage: python train_decoder_only.py -config cfg.yml
"""
import argparse
import os
import datetime
import sys
import torch.utils.tensorboard as tb
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from Dataset import get_datasets
from model_decoder_only import ModelDecoderOnly as Model
import torch.optim as optim
import time
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim


SAVE_EVERY = 2000                 # save checkpoint and validate every this many steps
CHECKPOINT_NAME = "decoder_only_ckpt.pth"


def get_psnr(img1, img2):
    psnr = []
    for i in range(img1.shape[0]):
        dimg1 = img1[i].detach().cpu().numpy().astype(float).transpose(1, 2, 0)
        dimg2 = img2[i].detach().cpu().numpy().astype(float).transpose(1, 2, 0)
        psnr.append(compare_psnr(dimg1, dimg2, data_range=1))
    return psnr


def get_ssim(img1, img2):
    ssim = []
    for i in range(img1.shape[0]):
        dimg1 = img1[i].detach().cpu().numpy().transpose(1, 2, 0)
        dimg2 = img2[i].detach().cpu().numpy().transpose(1, 2, 0)
        ssim.append(compare_ssim(dimg1, dimg2, multichannel=True))
    return ssim


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


class Tee:
    """Write output to both terminal and log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def set_init():
    parser = argparse.ArgumentParser(description=globals()["__doc__"])
    parser.add_argument('-config', help='Set configs file', default="cfg.yml", type=str)
    parser.add_argument("--resume_training", action="store_true", help="Whether to resume training", default=False)
    parser.add_argument("--seed", help="random seed", default=10, type=int)
    parser.add_argument("--gpus", default="0,1,2,3", type=str,
                        help="comma-separated GPU ids, e.g. '0' for single GPU, '0,1,2,3' for 4 GPUs")
    parser.add_argument("--batch", default=None, type=int,
                        help="override batch size; default = number of GPUs (1 sample per GPU)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    config = dict2namespace(config)

    try:
        os.mkdir('tensorboard')
        os.mkdir('checkpoint')
    except OSError:
        pass
    tb_path = f"tensorboard/tb_decoder_only_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = f"checkpoint/ckpt_decoder_only_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if not os.path.isdir(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    args.checkpoint_dir = checkpoint_dir
    tb_logger = tb.SummaryWriter(log_dir=tb_path)

    # also write training log to a file (flush every print so output survives SSH disconnects)
    log_path = os.path.join(checkpoint_dir, "train.log")
    sys.stdout = Tee(sys.stdout, open(log_path, 'w', buffering=1))
    print(f'log file: {log_path}')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    return args, config, tb_logger


def get_Loss(x: torch.Tensor, gt: torch.Tensor):
    assert x.shape == gt.shape, f"x and gt not match, x:{x.shape}, gt:{gt.shape}"
    l1 = nn.L1Loss()
    loss = l1(x, gt)
    return loss


class Run:
    def __init__(self):
        self.args, self.config, self.tb_logger = set_init()
        self.device_ids = [int(g) for g in self.args.gpus.split(',')]
        self.batch_size = self.args.batch if self.args.batch is not None else len(self.device_ids)
        primary = self.device_ids[0]
        self.device = torch.device(f"cuda:{primary}" if torch.cuda.is_available() else "cpu")

        self.model = Model().to(self.device)
        self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)

    def train(self):
        optimizer = optim.AdamW(self.model.parameters(), lr=self.config.optim.lr, betas=(0.9, 0.99),
                                weight_decay=self.config.optim.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.config.train.total_iters, eta_min=self.config.optim.min_lr)

        current_iter = 0
        if self.args.resume_training:
            states = torch.load(os.path.join(self.config.data.pre_model, CHECKPOINT_NAME))
            if isinstance(states, (tuple, list)):
                states = states[0]
            self.model.load_state_dict(states)

        dataset = get_datasets(self.config)
        train_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8
        )
        print('-------------start----------------')
        epoch = 0
        while current_iter <= self.config.train.total_iters:
            if current_iter > self.config.train.total_iters:
                break
            for batch_idx, (data, event, target) in enumerate(train_loader):
                current_iter += 1
                self.model.train()
                train_loss_list = []
                tr_psnr_list = []
                tr_ssim_list = []

                data = data.to(self.device)
                event = event.to(self.device)
                target = target.to(self.device)

                optimizer.zero_grad()
                data_start = time.time()
                ifn = self.model(data, event)
                one_iter_time = time.time() - data_start

                loss = get_Loss(ifn, target)
                train_loss_list.append(loss.item())
                tr_psnr_list.extend(get_psnr(ifn, target))
                tr_ssim_list.extend(get_ssim(ifn, target))

                loss.backward()
                optimizer.step()
                scheduler.step()

                train_loss = sum(train_loss_list) / len(train_loss_list)
                tr_mean_psnr = sum(tr_psnr_list) / len(tr_psnr_list)
                tr_mean_ssim = sum(tr_ssim_list) / len(tr_ssim_list)

                if current_iter % SAVE_EVERY == 0:
                    self.save_model()
                    self.val()

                if current_iter % 200 == 0:
                    self.tb_logger.add_scalar("total_loss", train_loss, global_step=epoch)
                    self.tb_logger.add_scalar("tr_psnr", tr_mean_psnr, global_step=epoch)
                    self.tb_logger.add_scalar("tr_ssim", tr_mean_ssim, global_step=epoch)
                    print(f'epoch:{epoch}:{current_iter}    loss:{train_loss}   tr_psnr: {tr_mean_psnr}   '
                          f'tr_ssim: {tr_mean_ssim}   one_iter_time:{one_iter_time}')

            epoch += 1

        self.save_model()
        self.val()

    def save_model(self):
        states = self.model.state_dict(),
        torch.save(states, os.path.join(self.args.checkpoint_dir, CHECKPOINT_NAME))
        print('model saved')

    def val(self):
        print('val...')
        val_dataset = get_datasets(self.config, 'test')
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=8
        )
        val_psnr_list = []
        val_ssim_list = []
        val_time_list = []
        self.model.eval()
        with torch.no_grad():
            for idx, (data, event, target) in enumerate(val_loader):
                data, target, event = data.to(self.device), target.to(self.device), event.to(self.device)
                btime = time.time()
                ifn = self.model(data, event)
                dtime = time.time() - btime
                psnr = get_psnr(ifn, target)
                ssim = get_ssim(ifn, target)
                val_psnr_list.extend(psnr)
                val_ssim_list.extend(ssim)
                val_time_list.append(dtime)
            val_mean_psnr = sum(val_psnr_list) / len(val_psnr_list)
            val_mean_ssim = sum(val_ssim_list) / len(val_ssim_list)
            val_mean_time = sum(val_time_list) / len(val_time_list)
            print(f'val_psnr: {val_mean_psnr}, val_ssim: {val_mean_ssim}, average_time: {val_mean_time}')


if __name__ == '__main__':
    r = Run()
    r.train()
