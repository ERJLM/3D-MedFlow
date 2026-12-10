""" Script to compute multiple evaluation metrics. """
import argparse
from pathlib import Path
import sys
import os
import atexit
import glob
import re
import random

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

import torch
import torch.nn.functional as F
from monai.metrics import MultiScaleSSIMMetric, SSIMMetric, PSNRMetric
from monai import transforms
from monai.config import print_config
from monai.utils import set_determinism
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import pandas as pd
import numpy as np
import torchio as tio


from dataset.Singleres_dataset import Singleres_dataset


# Custom Dataset for Generated Samples
class GeneratedDataset(Dataset):
    """Loads all generated .pt or .nii.gz files in a directory regardless of original ID."""
    def __init__(self, root_dir, resolution=[48, 48, 48]):
        self.root_dir = root_dir
        self.resolution = resolution
        
        from monai.transforms import Compose, LoadImage, ResizeWithPadOrCrop, ScaleIntensity, ThresholdIntensity
        
        self.transform = Compose([
            LoadImage(ensure_channel_first=True),
            ScaleIntensity(minv=0, maxv=1.0),
            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
            ThresholdIntensity(threshold=1.0, above=False, cval=1.0),
            ThresholdIntensity(threshold=0, above=True, cval=0)
        ])
        
        self.transform_tensor = Compose([
            ScaleIntensity(minv=0, maxv=1.0),
            ResizeWithPadOrCrop(spatial_size=(192, 192, 192)),
            ThresholdIntensity(threshold=1.0, above=False, cval=1.0),
            ThresholdIntensity(threshold=0, above=True, cval=0)
        ])

        self.files = sorted(
            glob.glob(os.path.join(root_dir, "*.nii.gz")) + 
            glob.glob(os.path.join(root_dir, "*.pt"))
        )
        if len(self.files) == 0:
            raise FileNotFoundError(f"No .nii.gz or .pt files found in {root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        
        cls_idx = -1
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

class RandomPairDataset(Dataset):
    """Yields distinct pairs (img_i, img_j) with i < j from a dataset to measure diversity."""
    def __init__(self, base_dataset, num_pairs=None, seed=2):
        self.base_dataset = base_dataset
        n = len(base_dataset)
        if n < 2:
            self.pairs = []
            return

        # All unique unordered pairs (i, j) with i < j
        all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        rng = random.Random(seed)
        rng.shuffle(all_pairs)

        # Default to N pairs if num_pairs is None; use all pairs if num_pairs <= 0
        if num_pairs is None:
            target_pairs = min(n, len(all_pairs))
        elif num_pairs <= 0:
            target_pairs = len(all_pairs)
        else:
            target_pairs = min(num_pairs, len(all_pairs))

        self.pairs = all_pairs[:target_pairs]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        img_i = self.base_dataset[i][0]
        img_j = self.base_dataset[j][0]
        return img_i, img_j


def compute_diversity_ms_ssim(dataset, ms_ssim_metric, device, batch_size, num_workers, num_pairs, seed, desc):
    """Computes pairwise 3D MS-SSIM across distinct samples within a single dataset."""
    if len(dataset) < 2:
        print(f"[Warning] Fewer than 2 samples in dataset ({len(dataset)}). Skipping {desc}.")
        return float("nan"), float("nan"), 0

    pair_ds = RandomPairDataset(dataset, num_pairs=num_pairs, seed=seed)
    pair_loader = DataLoader(
        pair_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    scores = []
    with torch.no_grad():
        for img_i, img_j in tqdm(pair_loader, desc=desc):
            img_i = img_i.to(device)
            img_j = img_j.to(device)
            batch_scores = ms_ssim_metric(img_i, img_j).view(-1).cpu()
            scores.append(batch_scores)

    all_scores = torch.cat(scores, dim=0)
    return all_scores.mean().item(), all_scores.std().item(), len(all_scores)

def main(args):
    set_determinism(seed=args.seed)
    print_config()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nReading CSV: {args.test_path}")
    df = pd.read_csv(args.test_path)
    
    if args.class_label.lower() != "all":
        target_class = int(args.class_label)
        df = df[df[args.label_col] == target_class]
        print(f"Filtered for class {target_class}: {len(df)} samples remaining.")
    else:
        print(f"Using all classes. Total samples: {len(df)}")
        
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

    # 1. Target Samples Loader
    if args.sample_type == "reconstructed":
        print(f"Mode: Reconstructions. Strict filename matching enabled.")
        samples_ds = Singleres_dataset(root_dir=args.sample_dir, train_path=temp_csv_path, generate_latents=False, is_image=False, return_latent=False)
    else:
        print(f"Mode: Generated. Loading all files in {args.sample_dir} regardless of name.")
        samples_ds = GeneratedDataset(root_dir=args.sample_dir)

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

    # Compute metrics
    ms_ssim_metric = MultiScaleSSIMMetric(spatial_dims=3, data_range=1.0)
    ssim_metric    = SSIMMetric(spatial_dims=3, data_range=1.0)
    psnr_metric = PSNRMetric(max_val=1.0)
    
    
    ms_ssim_scores = []
    ssim_scores    = []
    mse_scores     = []
    rmse_scores    = []
    mae_scores     = []
    psnr_scores    = []

    # Lists for t-SNE features and dynamically captured labels
    real_features_list = []
    sample_features_list = []
    real_labels_list = []
    sample_labels_list = []

    print("\nComputing metrics and extracting features...")
    # Zip will safely truncate to whichever list is shorter
    for (real_data, sample_data) in tqdm(zip(test_loader, samples_loader), total=min(len(test_loader), len(samples_loader))):
        real_img   = real_data[0].to(device)    # (B, C, D, H, W) in [0, 1]
        sample_img = sample_data[0].to(device)
        
        # Extract dynamic class labels for t-SNE
        real_labels_list.extend(real_data[2].numpy())
        sample_labels_list.extend(sample_data[2].numpy())

        with torch.no_grad():
            ms_ssim_scores.append(ms_ssim_metric(sample_img, real_img).cpu())
            ssim_scores.append(ssim_metric(sample_img, real_img).cpu())
            psnr_scores.append(psnr_metric(sample_img, real_img).cpu())
            

            mse = ((real_img - sample_img) ** 2).mean(dim=[1, 2, 3, 4])
            mse_scores.append(mse.cpu())
            
            rmse = torch.sqrt(mse)
            rmse_scores.append(rmse.cpu())

            mae = (real_img - sample_img).abs().mean(dim=[1, 2, 3, 4])
            mae_scores.append(mae.cpu())

            # Flatten spatial dimensions for t-SNE
            real_features_list.append(real_img.view(real_img.size(0), -1).cpu().numpy())
            sample_features_list.append(sample_img.view(sample_img.size(0), -1).cpu().numpy())

    ms_ssim_all = torch.cat(ms_ssim_scores, dim=0)
    ssim_all    = torch.cat(ssim_scores,    dim=0)
    mse_all     = torch.cat(mse_scores,     dim=0)
    rmse_all    = torch.cat(rmse_scores,    dim=0)
    mae_all     = torch.cat(mae_scores,     dim=0)
    psnr_all    = torch.cat(psnr_scores,    dim=0)
    
    # ── Diversity MS-SSIM (Intra-Generated) ──────────────
    print("\nComputing pairwise MS-SSIM for sample diversity...")
    gen_div_mean, gen_div_std, n_gen_pairs = compute_diversity_ms_ssim(
        dataset=samples_ds,
        ms_ssim_metric=ms_ssim_metric,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_pairs=args.num_diversity_pairs,
        seed=args.seed,
        desc="Diversity MS-SSIM (Gen vs Gen)",
    )
    
    print("\n── Summary ───────────────────────────────────────────────────")
    if args.sample_type == "generated":
        print("  WARNING: Paired metrics (SSIM, PSNR) are not mathematically valid for purely generated data vs real data.")
    print(f"  MS-SSIM : {ms_ssim_all.mean():.6f} ± {ms_ssim_all.std():.6f}  (higher is better)")
    print(f"  Gen-vs-Gen   MS-SSIM ({n_gen_pairs} pairs) : {gen_div_mean:.6f} ± {gen_div_std:.6f}  (lower is better)")
    print(f"  SSIM    : {ssim_all.mean():.6f} ± {ssim_all.std():.6f}  (higher is better)")
    print(f"  PSNR    : {psnr_all.mean():.6f} ± {psnr_all.std():.6f} dB     (higher is better)")
    print(f"  MSE     : {mse_all.mean():.6f} ± {mse_all.std():.6f}          (lower is better)")
    print(f"  RMSE    : {rmse_all.mean():.6f} ± {rmse_all.std():.6f}          (lower is better)")
    print(f"  MAE     : {mae_all.mean():.6f} ± {mae_all.std():.6f}          (lower is better)")
    
    print("──────────────────────────────────────────────────────────────")
  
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