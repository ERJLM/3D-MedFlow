""" Script to compute the FID and LPIPS. """
import argparse
from pathlib import Path
import sys
import os
import atexit
import glob
import random

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

import torch
import torch.nn.functional as F
from monai.metrics import FIDMetric
from monai.config import print_config
from monai.utils import set_determinism
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import numpy as np
import pandas as pd
import lpips
import torchio as tio

from dataset.Singleres_dataset import Singleres_dataset

import re
from monai.transforms import (Compose, LoadImage, ResizeWithPadOrCrop, ScaleIntensity, ThresholdIntensity)

# ── Custom Dataset for Generated Samples ──────────────────────────
class GeneratedDataset(Dataset):
    """Loads all generated .pt or .nii.gz files in a directory regardless of original ID."""
    def __init__(self, root_dir, resolution=[48, 48, 48], num_samples_per_class=None, class_label="all", seed=2):
        self.root_dir = root_dir
        self.resolution = resolution
        
        # For .nii.gz images
        self.transform = Compose([
            LoadImage(ensure_channel_first=True),
            ScaleIntensity(minv=0, maxv=1.0),
            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
            ThresholdIntensity(threshold=1.0, above=False, cval=1.0),
            ThresholdIntensity(threshold=0, above=True, cval=0)
        ])
        
        # For .pt tensors
        self.transform_tensor = Compose([
            ScaleIntensity(minv=0, maxv=1.0),
            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
            ThresholdIntensity(threshold=1.0, above=False, cval=1.0),
            ThresholdIntensity(threshold=0, above=True, cval=0)
        ])

        # Grab all valid files
        all_files = sorted(
            glob.glob(os.path.join(root_dir, "*.nii.gz")) + 
            glob.glob(os.path.join(root_dir, "*.pt"))
        )
        
        if len(all_files) == 0:
            raise FileNotFoundError(f"No .nii.gz or .pt files found in {root_dir}")

        # Group files by their class label parsed from the filename
        class_to_files = {}
        for f in all_files:
            match = re.search(r'class_(\d+)', os.path.basename(f))
            cls_idx = int(match.group(1)) if match else -1
            
            # Skip files that don't match the specific class if one is requested
            if class_label.lower() != "all" and cls_idx != int(class_label):
                continue
                
            if cls_idx not in class_to_files:
                class_to_files[cls_idx] = []
            class_to_files[cls_idx].append(f)
            
        rng = random.Random(seed)
        
        self.files = []
        for cls_idx, f_list in class_to_files.items():
            if num_samples_per_class is not None:
                rng.shuffle(f_list)
                self.files.extend(f_list[:num_samples_per_class])
            else:
                self.files.extend(f_list)
                
        self.files = sorted(self.files)
        
        if len(self.files) == 0:
             raise ValueError(f"No generated files left after filtering for class='{class_label}' and num_samples={num_samples_per_class}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        
        # Assumes filenames look like: 'sample_001_class_1_ddpm.nii.gz'
        cls_idx = -1 # Default if no class is found in the filename
        match = re.search(r'class_(\d+)', os.path.basename(file_path))
        if match:
            cls_idx = int(match.group(1))

        if file_path.endswith('.pt'):
            img = torch.load(file_path, map_location='cpu', weights_only=False)
            img = self.transform_tensor(img).to(torch.float32)
        else:
            img = self.transform(file_path).to(torch.float32)
            
        res_tensor = torch.tensor(self.resolution) / 64.0
        
        return img, file_path, torch.tensor(int(cls_idx)), res_tensor


def compute_lpips_3d(real_vol, sample_vol, lpips_fn, device):
    """Average LPIPS across axial, coronal, sagittal centre slices."""
    B, C, D, H, W = real_vol.shape
    scores = []

    def prep(sl):
        sl = sl * 2.0 - 1.0          # [0,1] -> [-1,1]
        if sl.shape[1] == 1:
            sl = sl.repeat(1, 3, 1, 1)
        return sl.to(device)

    with torch.no_grad():
        scores.append(lpips_fn(prep(real_vol[:, :, D // 2, :, :]),
                                prep(sample_vol[:, :, D // 2, :, :])).mean().item())
        scores.append(lpips_fn(prep(real_vol[:, :, :, H // 2, :]),
                                prep(sample_vol[:, :, :, H // 2, :])).mean().item())
        scores.append(lpips_fn(prep(real_vol[:, :, :, :, W // 2]),
                                prep(sample_vol[:, :, :, :, W // 2])).mean().item())
    return float(np.mean(scores))

def main(args):
    set_determinism(seed=args.seed)
    print_config()

    print(f"\nReading CSV: {args.test_path}")
    df = pd.read_csv(args.test_path)
    
    if args.class_label.lower() != "all":
        target_class = int(args.class_label)
        df = df[df[args.label_col] == target_class]
        print(f"Filtered for class {target_class}: {len(df)} real samples remaining.")
    else:
        print(f"Using all classes. Total real samples: {len(df)}")
        
    if args.num_samples_per_class is not None:
        df = df.sample(frac=1, random_state=args.seed) \
               .groupby(args.label_col) \
               .head(args.num_samples_per_class) \
               .reset_index(drop=True)
        
        print(f"Sampled up to {args.num_samples_per_class} patients per class. Final sample count: {len(df)}")
        
    temp_csv_path = args.test_path.replace(".csv", f"_temp_eval_{args.seed}.csv")
    df.to_csv(temp_csv_path, index=False)
    print(f"Saved temporary evaluation CSV to: {temp_csv_path}\n")

    def cleanup_temp_csv():
        if os.path.exists(temp_csv_path):
            os.remove(temp_csv_path)
    atexit.register(cleanup_temp_csv)
    # ──────────────────────────────────────────────────────────────────

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("Warvito/MedicalNet-models", "medicalnet_resnet50_23datasets")
    model = model.to(device)
    model.eval()
    
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()

    # ── Loaders ───────────────────────────────────────────────────────
    
    # Determine which Dataset to use for the target folder
    if args.sample_type == "reconstructed":
        print(f"Mode: Reconstructions. Strict filename matching enabled.")
        samples_ds = Singleres_dataset(root_dir=args.sample_dir, train_path=temp_csv_path, generate_latents=False, is_image=False, return_latent=False)
    else:
        print(f"Mode: Generated. Loading all files in {args.sample_dir} regardless of name.")
        samples_ds = GeneratedDataset(
            root_dir=args.sample_dir,
            num_samples_per_class=args.num_samples_per_class,
            class_label=args.class_label,
            seed=args.seed
        )

    print(f"{len(samples_ds)} target images found.")
    
    samples_loader = DataLoader(
        samples_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Real Dataset Loader
    test_ds = Singleres_dataset(root_dir=args.root_dir, train_path=temp_csv_path, generate_latents=False, is_image=True, return_latent=False)
    print(f"{len(test_ds)} real images found.")
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=False,
        persistent_workers=True,
    )

    # ── Extract Features ──────────────────────────────────────────────
    samples_features = []
    for data in tqdm(samples_loader, desc="Extracting Target Features"):
        img = data[0].to(device)
        with torch.no_grad():
            outputs = model(img)
            outputs = F.adaptive_avg_pool3d(outputs, (1, 1, 1)).view(outputs.size(0), -1)
        samples_features.append(outputs.cpu())
        
    if len(samples_features) == 0:
        raise ValueError("Failed to extract any features from the target folder. Ensure the folder contains valid volumes.")
    samples_features = torch.cat(samples_features, dim=0)

    test_features = []
    for data in tqdm(test_loader, desc="Extracting Real Features"):
        img = data[0].to(device)
        with torch.no_grad():
            outputs = model(img)
            outputs = F.adaptive_avg_pool3d(outputs, 1).squeeze(-1).squeeze(-1).squeeze(-1)
        test_features.append(outputs.cpu())
        
    if len(test_features) == 0:
        raise ValueError("Failed to extract any features from the real test set. Check your CSV filtering.")
    test_features = torch.cat(test_features, dim=0)
    
    # ── Metrics ───────────────────────────────────────────────────────
    lpips_scores = []
    
    # Compute LPIPS
    if args.sample_type == "reconstructed":
        if len(test_ds) != len(samples_ds):
            print(f"\n[Warning] Size mismatch in reconstruction mode! Real: {len(test_ds)}, Reconstructed: {len(samples_ds)}.")
            print("LPIPS will truncate calculation to the shorter dataset.")
        
        for (real_data, sample_data) in tqdm(zip(test_loader, samples_loader), total=min(len(test_loader), len(samples_loader)), desc="Computing LPIPS"):
            real_img   = real_data[0].to(device)
            sample_img = sample_data[0].to(device)
            lpips_scores.append(compute_lpips_3d(real_img, sample_img, lpips_fn, device))
    else:
        # For completely random generated samples, map each sample to a randomly selected real image
        rng = np.random.default_rng(seed=args.seed)
        random_real_indices = rng.choice(len(test_ds), size=len(samples_ds), replace=True)
        
        for s_idx, sample_data in enumerate(tqdm(samples_loader, desc="Computing LPIPS (Random Alignment)")):
            sample_img = sample_data[0].to(device)
            
            # Map batch indices to corresponding selected real dataset entries
            r_idx = random_real_indices[s_idx * args.batch_size : (s_idx + 1) * args.batch_size]
            
            # Fetch real volumes manually via dataset references 
            real_imgs = []
            for idx in r_idx:
                real_imgs.append(test_ds[idx][0].unsqueeze(0))
            real_img = torch.cat(real_imgs, dim=0).to(device)
            
            lpips_scores.append(compute_lpips_3d(real_img, sample_img, lpips_fn, device))

    # Compute FID 
    metric = FIDMetric()
    fid = metric(test_features, samples_features)
    
    # Intra-dataset FID
    n = len(test_features)
    half = n // 2
    if half >= 2: 
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(n, generator=generator)
        split_a = test_features[indices[:half]]
        split_b = test_features[indices[half: half * 2]]
        intra_fid = metric(split_a, split_b)
    else:
        print("[Warning] Too few real samples to safely compute intra-dataset FID split.")
        intra_fid = float('nan')
    
    print("\n── Summary ───────────────────────────────────────────────────", flush=True)
    print(f"  Real Samples evaluated:        {len(test_features)}")
    print(f"  Target Samples evaluated:      {len(samples_features)}")
    #print(f"  Intra-dataset FID:  {intra_fid:.10f}  (lower is better)", flush=True)
    print(f"  FID  (generated vs real):      {fid:.10f}        (lower is better)", flush=True)
    #print(f"  FID  gap:                      {fid - intra_fid:.10f}", flush=True)
    print(f"  LPIPS(generated vs real):      {np.mean(lpips_scores):.10f} ± {np.std(lpips_scores):.10f}  (lower is better)", flush=True)
    print("──────────────────────────────────────────────────────────────", flush=True)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=2, help="Random seed to use.") 
    parser.add_argument("--root_dir", default="", help="Path to folder with the images.")
    parser.add_argument("--sample_dir", default="", help="Path to folder with the samples to evaluate.")
    parser.add_argument("--test_path", default="", help="Path to the CSV file containing the paths to the test images.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of loader workers")

    parser.add_argument("--sample_type", type=str, choices=["generated", "reconstructed"], default="generated", 
                        help="Choose 'generated' to ignore filenames, or 'reconstructed' to match patient IDs from the CSV.")

    parser.add_argument("--num_samples_per_class", type=int, default=None, help="Number of patients to select per class. If None, uses all.")
    parser.add_argument("--class_label", type=str, default="all", help="Specific class label to evaluate (0, 1, or 2), or 'all' to use the entire test set.")
    parser.add_argument("--label_col", type=str, default="diagnosis", help="The name of the column in your CSV that holds the class labels.")

    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)