"""Export CIFAR-100 to PNG folders for FID/PRDC (CIFAR-100 version of cifar10_batch_to_image.py).

Reads the python-pickle files that torchvision downloads during training:
  ddim_cifar100/datasets/cifar100/cifar-100-python/train        (50,000 images)
  ddim_cifar100/datasets/cifar100_test/cifar-100-python/test    (10,000 images)
and writes
  ddim_cifar100/datasets/cifar100/train/  (real set used by cifar100_sampling_new.sh)
  ddim_cifar100/datasets/cifar100/test/
File names: <prefix>_<index>_<fine label>_<original name>.
"""
import os
import pickle

from PIL import Image


def unpickle(file):
    with open(file, 'rb') as fo:
        return pickle.load(fo, encoding='bytes')


def save_images_from_file(pickle_file, output_dir, prefix):
    batch = unpickle(pickle_file)
    data = batch[b'data']
    labels = batch[b'fine_labels']        # CIFAR-100 has fine (100) and coarse (20) labels
    filenames = batch[b'filenames']

    data = data.reshape(-1, 3, 32, 32)  # (num_images, channels, height, width)
    data = data.transpose(0, 2, 3, 1)   # (num_images, height, width, channels)

    os.makedirs(output_dir, exist_ok=True)
    for i, img_array in enumerate(data):
        orig_name = filenames[i].decode('utf-8')
        filename = f"{prefix}_{i}_{labels[i]}_{orig_name}"
        Image.fromarray(img_array).save(os.path.join(output_dir, filename))
    print(f"Saved {len(data)} images to {output_dir}")


save_images_from_file("ddim_cifar100/datasets/cifar100/cifar-100-python/train",
                      "ddim_cifar100/datasets/cifar100/train", "train")
save_images_from_file("ddim_cifar100/datasets/cifar100_test/cifar-100-python/test",
                      "ddim_cifar100/datasets/cifar100/test", "test")
