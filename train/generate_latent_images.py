

import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)
from torch.utils.data import DataLoader
from AutoEncoder.model.PatchVolume import patchvolumeAE 
from dataset.Singleres_dataset import Singleres_dataset
import torch
from os.path import join
import argparse
import torchio as tio


def generate(args):

    tr_dataset = Singleres_dataset(root_dir=args.data_path, train_path=args.train_path, generate_latents = True)

    tr_dataloader = DataLoader(tr_dataset, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    AE_ckpt = args.AE_ckpt
    AE = patchvolumeAE.load_from_checkpoint(AE_ckpt)
    AE = AE.to(device)
    AE.eval()
        
  
    for sample,paths, _, _ in tr_dataloader:
        sample = sample.to(device)
        
        with torch.no_grad():
            z =  AE.patch_encode(sample,patch_size = 64)
            
            ae_min = AE.codebook.embeddings.min()
            ae_max = AE.codebook.embeddings.max()
            output = ((z - ae_min) /
            (ae_max -
            ae_min)) * 2.0 - 1.0
            
        output = output.cpu()
        for idx, path in enumerate(paths):
            output_ = output[idx]
            
            dir_name = os.path.basename(os.path.dirname(path))
            latent_dir_name = dir_name + '_latents_fold4'
            path = path.replace(dir_name, latent_dir_name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            if path.endswith('.nii.gz'):
                path = path[:-7] + '.pt'
            elif path.endswith('.nii'):
                path = path[:-4] + '.pt'
            else:
                path = os.path.splitext(path)[0] + '.pt'
                
            torch.save(output_, path)   
            

if __name__ == "__main__":
 
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default='', help="Path to folder with the images.")
    parser.add_argument("--train-path", type=str, default='', help="Path to the CSV file containing the paths to the images.")
    parser.add_argument("--AE-ckpt", type=str, default='', help="Path to the autoencoder checkpoint.") 
    parser.add_argument("--batch-size", type=int, default=4) 
    parser.add_argument("--num-workers", type=int, default=4) 
    args = parser.parse_args()
    generate(args)



