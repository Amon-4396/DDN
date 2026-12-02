import cv2
import numpy as np
import torch
import os
import h5py
from model import Model as Model
import time
from torchvision import utils as vtils
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

#test_load_path = r'/home/disk1/zzh/event_deblur/dataset/GOPRO_stack/test'
test_load_path = r'/home/disk1/zzh/event_deblur/dataset/REBLUR/test'
#pre_trained_model = r'/home/disk1/zzh/event_deblur/checkpoint/gopro_ckpt.pth'
pre_trained_model = r'/home/disk1/zzh/event_deblur/checkpoint/real_ckpt.pth'
result_path = r'/home/disk1/zzh/event_deblur/result/REV'
save_result = False

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#using_event = False
#start_index = 0

# for the real dataset, change ns to the corresponding test set names
#ns = ['GOPR0384_11_00', 'GOPR0384_11_05', 'GOPR0385_11_01', 'GOPR0396_11_00', 'GOPR0410_11_00', 'GOPR0854_11_00'
#                      , 'GOPR0862_11_00', 'GOPR0868_11_00', 'GOPR0869_11_00', 'GOPR0871_11_00', 'GOPR0881_11_01']

#ns = ['1-1-50', '1-1-50-xiaohui', '1-1-100', '1-1-100-xiaohui', '1-1-200', '1-1-200-xiaohui', '1-2-a01', '1-2-a01-reverse',
#      '1-2-a01-reverse-xiaohui', '1-2-a01-xiaohui', '1-2-circle', '1-2-circle-xiaohui', '1-3-circle-50-logo', '1-3-circle-100',
#      '1-3-circle-100-logo', '1-3-line-50', '1-3-line-50-logo', '1-3-line-100', '1-3-line-100-logo', '1-4-l-50', '1-4-l-100',
#      '1-4-l-200', '1-4-l-a01', '1-4-l-circle-100', '1-4-r-50', '1-4-r-100', '1-4-r-200', '1-4-r-a01', '1-4-r-circle-100']

ns = ['1-1-50', '1-1-100', '1-1-200',
      '1-2-circle', '1-3-circle-100',
      '1-3-line-50', '1-3-line-100',
      '1-4-r-50', '1-4-r-100', '1-4-r-200']

def rgb_to_gray_batch(input_tensor):
    assert input_tensor.shape[2] == 3
    input_tensor = np.array(input_tensor.cpu())
    out = []
    for i in range(4):
        ts = input_tensor[0, i, :, :, :].transpose(1, 2, 0)
        gray_ts = cv2.cvtColor(ts, cv2.COLOR_BGR2GRAY)
        out.append(gray_ts)
    return np.expand_dims(np.stack(out, axis=0), axis=0)


def get_psnr(img1, img2):
    img1 = img1.cpu().numpy().astype(float).transpose(1, 2, 0)
    img2 = img2.cpu().numpy().astype(float).transpose(1, 2, 0)
    return compare_psnr(img1, img2, data_range=1)

def get_ssim(img1, img2):
    # Note: SSIM expects input in [0, 1]
    img1 = img1.cpu().numpy().transpose(1, 2, 0)
    img2 = img2.cpu().numpy().transpose(1, 2, 0)
    return compare_ssim(img1, img2, multichannel=True)


def save_img_tensor(tensor, ndir, index):
    folder_path = os.path.join(result_path, ndir)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    assert len(tensor.shape) == 4 and tensor.shape[0] == 1
    ts = tensor.cpu()
    temp = ts[:, 0, :, :].clone()
    ts[:, 0, :, :] = ts[:, 2, :, :]
    ts[:, 2, :, :] = temp

    vtils.save_image(ts, os.path.join(folder_path, f'{index}.png'))


def get_frame(h5_file, index):
    frame = h5_file['images']['image{:09d}'.format(index)][:]
    return torch.from_numpy(frame).float() / 255.


def get_gt_frame(h5_file, index):
    frame = h5_file['sharp_images']['image{:09d}'.format(index)][:]
    return torch.from_numpy(frame).float() / 255.


def get_voxel(h5_file, index):
    voxel = h5_file['voxels']['voxel{:09d}'.format(index)][:]
    voxel = torch.from_numpy(voxel).float() / abs(max(voxel.min(), voxel.max(), key=abs))  # -1 ~ 1
    return voxel


def test1(model=None):
    if not model:
        model = Model().to(device)
        model = torch.nn.DataParallel(model)

        states = torch.load(pre_trained_model)
        model.load_state_dict(states[0])

    model.eval()
    dtime_list = []
    print('test...')

    psnr_list = []
    ssim_list = []
    with torch.no_grad():
        for n in ns:
            f = h5py.File(test_load_path + '/' + n + '.h5', 'r')
            for idx in range(len(f['images'])):
                dt = get_frame(f, idx).unsqueeze(0).to(device)
                event = get_voxel(f, idx).unsqueeze(0).to(device)
                gt = get_gt_frame(f, idx).to(device)
                dt = dt[:,:,0:256,0:320]
                event = event[:,:,0:256,0:320]
                gt = gt[:,0:256,0:320]

                btime = time.time()
                ifn = model(dt, event)
                dtime = time.time() - btime
                dtime_list.append(dtime)
                if save_result:
                    save_img_tensor(ifn, n, idx)  # save result

                psnr = get_psnr(ifn.squeeze(0), gt)
                ssim = get_ssim(ifn.squeeze(0), gt)
                psnr_list.append(psnr)
                ssim_list.append(ssim)
                print(f'{n} -> {idx},  psnr: {psnr}, ssim: {ssim}')
    mean_test_time = sum(dtime_list) / len(dtime_list)
    mean_psnr = sum(psnr_list) / len(psnr_list)
    mean_ssim = sum(ssim_list) / len(ssim_list)
    print(f'test......average_time: {mean_test_time}, average_psnr: {mean_psnr}, average_ssim: {mean_ssim}')


if __name__ == '__main__':
    test1()
