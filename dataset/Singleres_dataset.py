

import numpy as np
import torch
from torch.utils.data.dataset import Dataset
import os
import glob
import numpy as np
import json 
import torchio as tio
import pandas as pd
from monai.transforms import (Compose, LoadImage, ResizeWithPadOrCrop, ScaleIntensity, ThresholdIntensity)


class Singleres_dataset(Dataset):
    def __init__(self, root_dir=None, train_path=None, resolution= [48,48,48], generate_latents= False, is_image=True, return_latent=True):
        self.all_files = []
        self.resolution = resolution
        self.generate_latents = generate_latents
        self.is_image = is_image
        self.return_latent = return_latent
        self.transform_lat = Compose([LoadImage(ensure_channel_first=True)])
        
        self.transform = Compose([LoadImage(ensure_channel_first=True),
                            ScaleIntensity(minv=0, maxv=1.0),
                            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
                            ThresholdIntensity(threshold=1.0, above=False, cval=1.0),
                            ThresholdIntensity(threshold=0, above=True, cval=0),])
        
        self.transform_tensor = Compose([ ScaleIntensity(minv=0, maxv=1.0),
                            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
                            ThresholdIntensity(threshold=1.0, above=False, cval=1.0),
                            ThresholdIntensity(threshold=0, above=True, cval=0),])
        
            
        if train_path.endswith('csv'):
            df_train = pd.read_csv(train_path)
            
            df_train = df_train.replace({'diagnosis':{'CN':0, 'AD':1, 'nAD':2}})
            train_data = df_train.to_dict(orient='records')
            
            for row in train_data:
                file_paths = []
                value = row['img']
                key = row['diagnosis']
                
                if not is_image:
                    if value.endswith('.nii.gz'):
                        value = value[:-7] + '.pt'
                    
                paths_to_check = value if isinstance(value, list) else [value]
                
                for path in paths_to_check:
                    full_path = os.path.join(root_dir, path)
                    
                    if os.path.isfile(full_path):
                        file_paths.append(full_path)
                    else:
                        print(f"Warning: Missing file skipped -> {full_path}")
                
                for file_path in file_paths:
                    self.all_files.append({key: file_path})
                    
            self.file_num = len(self.all_files)
            
        elif root_dir.endswith('json'):
            with open(root_dir) as json_file:
                dataroots = json.load(json_file)

            for key,value in dataroots.items():
                file_paths = []
                if not generate_latents:
                    value = value+'_latents'
                file_paths =  glob.glob(value+'/*.nii.gz', recursive=True)
                if len(file_paths[0]) == 0:
                    raise FileNotFoundError(f"No .nii.gz files found in directory: {value}")
                
                for file_path in file_paths:
                        
                    self.all_files.append({key:file_path})

            self.file_num = len(self.all_files)
            
        print(f"Total files : {self.file_num}")
        

    def __len__(self):
        return self.file_num


    def __getitem__(self, index):
        if self.generate_latents:
            cls_idx , file_path = list(self.all_files[index].items())[0]
            
            if self.is_image:
                img = self.transform(file_path).to(torch.float32)
            else:
                img = torch.load(file_path).to(torch.float32)
                img = self.transform_tensor(img).to(torch.float32)
                
            imageout = img * 2 - 1 # scale from [0, 1] to [-1, 1]
            
            return imageout, file_path, torch.tensor(int(cls_idx)), torch.tensor(self.resolution)/64.0
        else:
            cls_idx , file_path = list(self.all_files[index].items())[0]
            
            if self.is_image:
                if self.return_latent:
                    img = self.transform_lat(file_path).to(torch.float32)
                else:
                    img = self.transform(file_path).to(torch.float32)
            else:
                img = torch.load(file_path).to(torch.float32)
                
                if not self.return_latent:
                    img = self.transform_tensor(img).to(torch.float32)
            
            return img, file_path, torch.tensor(int(cls_idx)), torch.tensor(self.resolution)/64.0