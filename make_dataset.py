# -*- coding: UTF-8 -*-
import os
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import scipy.io as sio
from torchvision.transforms import transforms
import math

class MFPT15C(Dataset):
    def __init__(self, transform=None):
        self.transform = transform
        self.size = 0
        self.data = []
        self.label = []
        files = ['data_path']
        for i in range(len(files)):
            if not os.path.isfile(files[i]):
                print(files[i] + 'does not exist')
            data = sio.loadmat(files[i])['bearing']['gs'][0,0]
            num_samples = 140
            for j in range(num_samples):
                start_index = j * 1024
                end_index = start_index + 1024
                sample = data[start_index:end_index]
                self.data.append(sample)
                self.label.append(i)
                self.size += 1
    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        sample = {'data': self.data[idx][:,0], 'label': self.label[idx]}

        if self.transform:
            sample = self.transform(sample)
        return sample

class ToTensor(object):
    def __call__(self, sample):
        data = sample['data']
        return {'data': torch.Tensor(data),
                'label': sample['label']}

def split_to_train_test_set(train_ratio: float, origin_dataset: torch.utils.data.Dataset, num_classes: int, random_split: bool = False):
    '''
    :param train_ratio: split the ratio of the origin dataset as the train set
    :type train_ratio: float
    :param origin_dataset: the origin dataset
    :type origin_dataset: torch.utils.data.Dataset
    :param num_classes: total classes number, e.g., ``10`` for the MNIST dataset
    :type num_classes: int
    :param random_split: If ``False``, the front ratio of samples in each classes will
            be included in train set, while the reset will be included in test set.
            If ``True``, this function will split samples in each classes randomly. The randomness is controlled by
            ``numpy.randon.seed``
    :type random_split: int
    :return: a tuple ``(train_set, test_set)``
    :rtype: tuple
    '''
    label_idx = []
    for i in range(num_classes):
        label_idx.append([])

    for i, item in enumerate(origin_dataset):
        y = item['label']
        if isinstance(y, np.ndarray) or isinstance(y, torch.Tensor):
            y = y.item()
        label_idx[y].append(i)
    train_idx = []
    test_idx = []
    if random_split:
        for i in range(num_classes):
            np.random.shuffle(label_idx[i])

    for i in range(num_classes):
        pos = math.ceil(label_idx[i].__len__() * train_ratio)
        train_idx.extend(label_idx[i][0: pos])
        test_idx.extend(label_idx[i][pos: label_idx[i].__len__()])

    return torch.utils.data.Subset(origin_dataset, train_idx), torch.utils.data.Subset(origin_dataset, test_idx)