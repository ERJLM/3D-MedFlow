
import torch
from torch.utils.data.dataset import Dataset
import os
import random
import glob
import torchio as tio
import json
import random
import pandas as pd
from monai.transforms import (Compose, LoadImage, ResizeWithPadOrCrop, ScaleIntensity)

class VQGANDataset(Dataset):
    def __init__(self, root_dir=None, train_path=None, val_path=None, split='train',stage = 1,patch_size = 64):
        randnum = 216
        self.file_names = []
        self.stage = stage
        self.transform = Compose([LoadImage(ensure_channel_first=True),
                            ScaleIntensity(minv=0.0, maxv=1.0),
                            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
                            ThresholdIntensity(threshold=1, above=False, cval=1.0),
                            ThresholdIntensity(threshold=0, above=True, cval=0),])
        #print(root_dir)
        if train_path.endswith('csv') and val_path.endswith('csv'):
            print('csv')
            df_train = pd.read_csv(train_path)
            train_data = df_train.to_dict(orient='records')
            for row in train_data:
                value = row['img']
                if type(value) == list:
                    for path in value:
                        full_path = os.path.join(root_dir, path)
                        self.train_file_names.append(full_path)
                else:
                    full_path = os.path.join(root_dir, value)
                    self.train_file_names.append(full_path)
            
            df_val = pd.read_csv(val_path)
            val_data = df_val.to_dict(orient='records')
            for row in val_data:
                value = row['img']
                if type(value) == list:
                    for path in value:
                        full_path = os.path.join(root_dir, path)
                        self.val_file_names.append(full_path)
                else:
                    full_path = os.path.join(root_dir, value)
                    self.val_file_names.append(full_path)
        
        
        random.seed(randnum)
        random.shuffle(self.train_file_names)
        random.shuffle(self.val_file_names)

        self.split = split
        if split == 'train':
            self.file_names = self.train_file_names
        elif split == 'val':
            self.file_names = self.val_file_names
        self.patch_sampler = tio.data.UniformSampler(patch_size)
        print(f'With patch size {str(patch_size)}')
        
    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, index):
        path = self.file_names[index]
        whole_img = self.transform(path)
        whole_img = tio.ScalarImage(tensor=whole_img, affine=whole_img.affine)
       
        if self.stage == 1 and self.split == 'train':
            img = None
            while img== None or img.data.sum() ==0:
                img = next(self.patch_sampler(tio.Subject(image = whole_img)))['image']
        elif self.stage ==2 and self.split == 'train':
            img = whole_img
            
        elif self.split =='val':
            img = whole_img
            
            
        imageout = img.data 
        
        imageout = imageout * 2 - 1
        imageout = imageout.type(torch.float32)

        if self.split =='val':
            return {'data': imageout , 'affine' : img.affine , 'path':path}
        else:
            return {'data': imageout}
