import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import utils as vtils

# ==============================================================================
# 1. Import the network structures of 5 algorithms from the baseline folder

try:
    from baseline.dstnet import DSTNet            # DSTNet (CVPR 2023)
    from baseline.fftformer import FFTformer      # FFTformer (CVPR 2023)
    from baseline.mimo_unet import MIMOUNet        # MIMO-UNet (ICCV 2021)
    from baseline.mprnet import MPRNet            # MPRNet (CVPR 2021)
    from baseline.nafnet import NAFNet            # NAFNet (ECCV 2022)
except ImportError as e:
    print(f"Import hint: some model imports failed, please check file/class names under the baseline folder.\nError details: {e}")

# ==============================================================================
# 2. Configure instantiation and .pth weight paths for the 5 models
# ==============================================================================
BASELINES_IMAGE = {
    'MPRNet': {
        'model_fn': lambda: MPRNet(),
        'ckpt_path': r'/home/disk1/zzh/event_deblur/checkpoint/duibi_yuxunlian/you/MPRNet/model_deblurring.pth'
    },
    'MIMO-UNet': {
        'model_fn': lambda: MIMOUNet(),
        'ckpt_path': r'/home/disk1/zzh/event_deblur/checkpoint/duibi_yuxunlian/you/MIMO-UNet/gopro.pth'
    },
    'NAFNet': {
        'model_fn': lambda: NAFNet(width=64),
        'ckpt_path': r'/home/disk1/zzh/event_deblur/checkpoint/duibi_yuxunlian/you/NAFNet/NAFNet-GoPro-width32.pth'
    },
    'DSTNet': {
        'model_fn': lambda: DSTNet(),
        'ckpt_path': r'/home/disk1/zzh/event_deblur/checkpoint/duibi_yuxunlian/you/DSTNet/DSTNet_GOPRO.pth'
    },
    'FFTformer': {
        'model_fn': lambda: FFTformer(),
        'ckpt_path': r'/home/disk1/zzh/event_deblur/checkpoint/duibi_yuxunlian/you/FFTformer/gopro.pth'
    }
}

# dataset and save paths
ms_rbd_test_path = r'/home/disk1/zzh/event_deblur/dataset/MS-RBD/test'
save_root_path = r'/home/disk1/zzh/event_deblur/result/MS_RBD_Comparisons'
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 3. Robust weight loading (handles module. prefix and various dict wrappers)
# ==============================================================================
def load_model_weights(model, ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # handle various saved formats (state_dict / params / model / plain dict)
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'params' in checkpoint:
            state_dict = checkpoint['params']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # strip the 'module.' prefix left by multi-GPU training
    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace('module.', '') if k.startswith('module.') else k
        clean_state_dict[name] = v
        
    model.load_state_dict(clean_state_dict, strict=False)
    return model

# ==============================================================================
# 4. Main inference loop
# ==============================================================================
def run_all_image_baselines():
    if not os.path.exists(ms_rbd_test_path):
        print(f"Test set path not found: {ms_rbd_test_path}")
        return

    npz_files = sorted([f for f in os.listdir(ms_rbd_test_path) if f.endswith('.npz')])
    print(f"Found {len(npz_files)} images in the MS-RBD test set (.npz files).\n")

    for algo_name, config in BASELINES_IMAGE.items():
        print(f"==================== Running comparison method: {algo_name} ====================")
        
        # check weight file
        if not os.path.exists(config['ckpt_path']):
            print(f"[Skipped] weight file not found: {config['ckpt_path']}, please fix the path!\n")
            continue

        # create a dedicated save folder for the current method
        algo_save_dir = os.path.join(save_root_path, algo_name)
        os.makedirs(algo_save_dir, exist_ok=True)
        print(f"Deblurred images will be saved to: {algo_save_dir}")

        try:
            # instantiate model and load weights
            model = config['model_fn']().to(device)
            model = load_model_weights(model, config['ckpt_path'])
            model.eval()

            with torch.no_grad():
                for idx, file_name in enumerate(npz_files):
                    file_path = os.path.join(ms_rbd_test_path, file_name)
                    data = np.load(file_path, allow_pickle=True)
                    
                    # 1. read blur1 and normalize to [0, 1]
                    blur_img = data['blur1'].astype(np.float32) / 255.0
                    img_tensor = torch.from_numpy(blur_img).unsqueeze(0).to(device)
                    
                    # ensure channel layout is [B, C, H, W]
                    if img_tensor.ndim == 4 and img_tensor.shape[-1] == 3:
                        img_tensor = img_tensor.permute(0, 3, 1, 2)

                    # 2. forward inference (image-only methods only take image tensors)
                    output = model(img_tensor)

                    # 3. handle multi-stage / multi-output models (e.g. MPRNet, MIMO-UNet return a list)
                    if isinstance(output, (list, tuple)):
                        output = output[0]

                    # 4. clamp to [0.0, 1.0] to avoid out-of-range noise
                    output = torch.clamp(output, 0.0, 1.0)

                    # 5. RGB/BGR channel fix and save
                    ts = output.cpu()
                    temp = ts[:, 0, :, :].clone()
                    ts[:, 0, :, :] = ts[:, 2, :, :]
                    ts[:, 2, :, :] = temp
                    
                    # keep the name consistent with the npz file, only change extension to .png
                    clean_save_name = file_name.replace('.npz', '.png')
                    save_file_path = os.path.join(algo_save_dir, clean_save_name)
                    
                    vtils.save_image(ts, save_file_path)

                    if (idx + 1) % 60 == 0 or (idx + 1) == len(npz_files):
                        print(f"[{algo_name}] progress: {idx + 1}/{len(npz_files)} images generated...")

            print(f"{algo_name} done! Images saved to {algo_save_dir}\n")

        except Exception as e:
            print(f"[{algo_name}] error encountered, skipped this model. Error info: {e}\n")

if __name__ == '__main__':
    run_all_image_baselines()
