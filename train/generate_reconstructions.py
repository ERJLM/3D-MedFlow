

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
os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"


def generate(args):

    tr_dataset = Singleres_dataset(root_dir=args.data_path, train_path=args.train_path, generate_latents = False, is_image=False)

    tr_dataloader = DataLoader(tr_dataset, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    AE_ckpt = args.AE_ckpt
    AE = patchvolumeAE.load_from_checkpoint(AE_ckpt)
    AE = AE.to(device)
    AE.eval()
  
    print(f"Found {len(tr_dataset)} samples.")
    for sample,paths, _, _ in tr_dataloader:
        print("Processing batch...")
        sample = sample.to(device)
        with torch.no_grad():
            
            sample = (((sample + 1.0) / 2.0) * (AE.codebook.embeddings.max() -
                                                            AE.codebook.embeddings.min())) + AE.codebook.embeddings.min()
            
            volume = AE.decode(sample, quantize=True)
            volume = (volume + 1.0) / 2.0
            output = torch.clamp(volume, 0.0, 1.0)
            
        output = output.cpu()
        for idx, path in enumerate(paths):
            output_ = output[idx]
            
            dir_name = os.path.basename(os.path.dirname(path))
            recon_dir_name = dir_name.replace('_latents', '_reconstructions')
            path = path.replace(dir_name, recon_dir_name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
                
            torch.save(output_, path)
            print(f"Saved to {path}")
              
            

if __name__ == "__main__":
 
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default='', help="Path to folder with the images.")
    parser.add_argument("--train-path", type=str, default='', help="Path to the CSV file containing the paths to the images.")
    parser.add_argument("--AE-ckpt", type=str, default='', help="Path to the autoencoder checkpoint.")
    parser.add_argument("--batch-size", type=int, default=2) 
    parser.add_argument("--num-workers", type=int, default=2) 
    args = parser.parse_args()
    generate(args)



