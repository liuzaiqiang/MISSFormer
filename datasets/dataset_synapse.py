import os
import multiprocessing
from file_load_audit import audited_read, file_event
import random
import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
import imgaug as ia
import imgaug.augmenters as iaa  # 导入iaa


def mask_to_onehot(mask, ):
    """
    Converts a segmentation mask (H, W, C) to (H, W, K) where the last dim is a one
    hot encoding vector, C is usually 1 or 3, and K is the number of class.
    """
    semantic_map = []
    mask = np.expand_dims(mask,-1)
    for colour in range (9):
        equality = np.equal(mask, colour)
        class_map = np.all(equality, axis=-1)
        semantic_map.append(class_map)
    semantic_map = np.stack(semantic_map, axis=-1).astype(np.int32)
    return semantic_map

# 图像增强与分割标签几何变换必须同步。原代码先将标签转为one-hot，然后由同一个确定性增强器处理图像及分割图，最后argmax恢复整数类别。保留原作者机制，同时需要在实际环境检查旧imgaug接口以及输出标签集合，防止插值引入非法标签。
def augment_seg(img_aug, img, seg ):
    seg = mask_to_onehot(seg)
    aug_det = img_aug.to_deterministic() 
    image_aug = aug_det.augment_image( img )

    segmap = ia.SegmentationMapOnImage( seg , nb_classes=np.max(seg)+1 , shape=img.shape )
    segmap_aug = aug_det.augment_segmentation_maps( segmap )
    segmap_aug = segmap_aug.get_arr_int()
    segmap_aug = np.argmax(segmap_aug, axis=-1).astype(np.float32)
    return image_aug , segmap_aug

def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label

def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


# PyTorch Dataset以文件列表为索引，从共享数据目录加载训练NPZ切片或测试H5病例。训练分支执行增强和尺寸调整，测试分支保留三维原始数组以便后续逐切片推理和病例级评价。文件列表的case_name提供可追踪标识，不能仅按不同目录的文件顺序匹配病例。
class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, img_size, norm_x_transform=None, norm_y_transform=None):
        self.norm_x_transform = norm_x_transform
        self.norm_y_transform = norm_y_transform
        self.split = split
        # 文件列表一次性读取后立即释放文件句柄，避免长期持有不必要的资源。
        list_path = os.path.join(list_dir, self.split+'.txt')
        with audited_read('split_list', list_path):
            with open(list_path, encoding='utf-8') as list_file:
                self.sample_list = list_file.readlines()
        # 同一训练Dataset跨epoch重建worker时，共享标志仍保留；按文件名而非worker去重。
        self._audit_indices = {}
        for sample_name in self.sample_list:
            name = sample_name.strip('\n')
            if name not in self._audit_indices:
                self._audit_indices[name] = len(self._audit_indices)
        self._audit_flags = multiprocessing.Array('b', len(self._audit_indices)) if self.split == 'train' else None
        self.data_dir = base_dir
        self.img_size = img_size

        # 测试病例不构造训练增强器，避免消耗 imgaug 的随机状态。
        if self.split == 'train':
            self.img_aug = iaa.SomeOf((0,4),[
                iaa.Flipud(0.5, name="Flipud"),
                iaa.Fliplr(0.5, name="Fliplr"),
                iaa.AdditiveGaussianNoise(scale=0.005 * 255),
                iaa.GaussianBlur(sigma=(1.0)),
                iaa.LinearContrast((0.5, 1.5), per_channel=0.5),
                iaa.Affine(scale={"x": (0.5, 2), "y": (0.5, 2)}),
                iaa.Affine(rotate=(-40, 40)),
                iaa.Affine(shear=(-16, 16)),
                iaa.PiecewiseAffine(scale=(0.008, 0.03)),
                iaa.Affine(translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)})
            ], random_order=True)

        

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            # NPZ 是压缩容器，数组实体读取完成后即可关闭文件，不改变原增强算法。
            try:
                with np.load(data_path) as data:
                    image, label = data['image'], data['label']
            except Exception as exc:
                file_event('FAILED', 'train_npz', data_path, error_type=type(exc).__name__, error=str(exc))
                raise
            audit_index = self._audit_indices[slice_name]
            if not self._audit_flags[audit_index]:
                with self._audit_flags.get_lock():
                    if not self._audit_flags[audit_index]:
                        file_event('SUCCESS', 'train_npz', data_path, image_shape=list(image.shape), label_shape=list(label.shape))
                        self._audit_flags[audit_index] = 1
            image,label = augment_seg(self.img_aug, image, label)
            x, y = image.shape
            if x != self.img_size or y != self.img_size:
                image = zoom(image, (self.img_size / x, self.img_size / y), order=3)  # why not 3?
                label = zoom(label, (self.img_size / x, self.img_size / y), order=0)

        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            # 通过上下文管理器及时关闭每个三维病例文件；切片推理使用已读取的独立数组。
            with audited_read('test_h5', filepath):
                with h5py.File(filepath, 'r') as data:
                    image, label = data['image'][:], data['label'][:]
        
        

        sample = {'image': image, 'label': label}
        if self.norm_x_transform is not None:
            sample['image'] = self.norm_x_transform(sample['image'].copy())
        if self.norm_y_transform is not None:
            sample['label'] = self.norm_y_transform(sample['label'].copy())
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample