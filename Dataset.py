import torch
import cv2
import numpy as np
import h5py
import torch.utils.data as data
from random import randrange
import os


def calculate_kernel_size(sigma):
    return int(6 * sigma + 1) | 1


def get_datasets(config, mod='train'):
    """
    file_path: path that contains the h5 file
    """
    if mod == 'train':
        file_path = config.data.datasets
    else:
        file_path = config.data.val_datasets
    h5_file_path = [os.path.join(file_path, s) for s in os.listdir(file_path)]
    datasets = [Dataset(config, h5_file, mod) for h5_file in h5_file_path]
    return data.ConcatDataset(datasets)


class Dataset(data.Dataset):
    def get_frame(self, index):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.data_path, 'r')
        frame = self.h5_file['images']['image{:09d}'.format(index)][:]
        return torch.from_numpy(frame).float() / 255.

    def get_gt_frame(self, index):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.data_path, 'r')
        frame = self.h5_file['sharp_images']['image{:09d}'.format(index)][:]
        return torch.from_numpy(frame).float() / 255.

    def get_voxel(self, index):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.data_path, 'r')
        voxel = self.h5_file['voxels']['voxel{:09d}'.format(index)][:]
        if self.norm_voxel:
            voxel = torch.from_numpy(voxel).float() / abs(max(voxel.min(), voxel.max(), key=abs))  # -1 ~ 1
        else:
            voxel = torch.from_numpy(voxel).float()
        return voxel

    def __init__(self, config, path, mod):
        super().__init__()
        self.config = config
        self.data_path = path
        self.mod = mod
        self.im_size = config.data.img_size
        self.crop_size = config.data.crop_size
        self.root_path = config.data.datasets
        with h5py.File(self.data_path, 'r') as file:
            self.dataset_len = len(file['images'].keys())
        self.h5_file = None
        self.norm_voxel = True

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, index):
        image = self.get_frame(index)
        sharp_image = self.get_gt_frame(index)
        event = self.get_voxel(index)

        if self.mod == 'train':
            y = randrange(0, self.im_size[0] - self.crop_size[0] + 1)
            x = randrange(0, self.im_size[1] - self.crop_size[1] + 1)
            image = self.randcrop(image, y, x)
            sharp_image = self.randcrop(sharp_image, y, x)
            event = self.randcrop(event, y, x)

            flip = np.random.random()
            image = self.randfilp(image, flip)
            sharp_image = self.randfilp(sharp_image, flip)
            event = self.randfilp(event, flip)

            rot = np.random.random()
            image = self.randrot(image, rot)
            sharp_image = self.randrot(sharp_image, rot)
            event = self.randrot(event, rot)

        return image, event, sharp_image

    def randcrop(self, tensor, y, x):
        return tensor[:, y:(y + self.crop_size[0]), x:(x + self.crop_size[1])]

    def randfilp(self, tensor, filp):
        if filp > 0.5:
            return tensor.flip(-2)
        else:
            return tensor

    def randrot(self, tensor, rot):
        if rot < 0.25:
            return torch.rot90(tensor, k=1, dims=[-1, -2])
        elif 0.25 < rot < 0.5:
            return torch.rot90(tensor, k=2, dims=[-1, -2])
        elif 0.5 < rot < 0.75:
            return torch.rot90(tensor, k=3, dims=[-1, -2])
        else:
            return tensor
        

