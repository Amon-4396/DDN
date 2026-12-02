import h5py
import os


def split_h5_file(filename, savepath):
    with h5py.File(filename, 'r') as h5_file:
        images = h5_file['images']
        sharp_images = h5_file['sharp_images']
        imgs = list(images)
        voxels = h5_file['voxels']
        voxs = list(voxels)

        num_data = len(images)  # total number of samples

        for i in range(num_data):
            image_data = images[imgs[i]]
            sharp_image_data = sharp_images[imgs[i]]
            voxel_data = voxels[voxs[i]]

            new_filename = f'{savepath +"/"+ imgs[i][5:]}.h5'  # new file name

            with h5py.File(new_filename, 'w') as new_h5_file:
                new_h5_file.create_dataset('image', data=image_data)
                new_h5_file.create_dataset('sharp_image', data=sharp_image_data)
                new_h5_file.create_dataset('voxel', data=voxel_data)
            if i % 10 == 0:
                print(f'current: {i+1 / num_data}%')


if __name__ == '__main__':
    files = os.listdir('GOPRO_save/train')
    for i, path in enumerate(files):
        os.makedirs(f'GOPRO_StackByNum/train/{path[:-3]}')
        split_h5_file(f'GOPRO_save/train/{path}', 'GOPRO_StackByNum/train/'+path[:-3])
        print(f'---------------total: {i+1 / len(files)}%')
