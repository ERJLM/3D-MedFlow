import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)
import torch
from torch import nn
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from collections import OrderedDict
from glob import glob
from time import time
import argparse
import logging
import os
import gc
from diffusion_model.BiFlowNet import BiFlowNet
from AutoEncoder.model.PatchVolume import patchvolumeAE
from utils_OTFlow import OTRFlowScheduler
import torchio as tio
from tqdm import tqdm
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, Callback, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger
from omegaconf import OmegaConf

import copy
from torch.amp import autocast, GradScaler
from torch.nn.attention import sdpa_kernel, SDPBackend
#from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
import random
from torch.optim.lr_scheduler import StepLR
from dataset.Singleres_dataset import Singleres_dataset
from torch.utils.data import DataLoader
from monai.transforms import SaveImage
import wandb

#################################################################################
#                             Perceptual Loss Class                             #
#################################################################################


def remove_outliers_3d(features, opening=5, closing=3, m=100.0, quant=0.02):
    """
    3D Adaptation of Algorithm 1 from Berrada et al. (2025).
    Masks out severe activation outliers in the decoder feature maps.
    """
    B, C, D, H, W = features.shape
    
    feat_flat = features.view(B, C, -1).float()
    q1 = torch.quantile(feat_flat, quant, dim=-1)[..., None, None, None].to(features.dtype)
    q2 = torch.quantile(feat_flat, 1.0 - quant, dim=-1)[..., None, None, None].to(features.dtype)
    
    # Thresholding by quantile + offset 'm'
    mask = (q1 - m < features) & (features < q2 + m)
    mask = mask.float()
    
    # Morphological Closing 
    if closing > 1:
        pad_c = (closing - 1) // 2
        mask = F.max_pool3d(mask, kernel_size=closing, stride=1, padding=pad_c)
        mask = -F.max_pool3d(-mask, kernel_size=closing, stride=1, padding=pad_c)
        
    # Morphological Opening 
    if opening > 1:
        pad_o = (opening - 1) // 2
        mask = -F.max_pool3d(-mask, kernel_size=opening, stride=1, padding=pad_o)
        mask = F.max_pool3d(mask, kernel_size=opening, stride=1, padding=pad_o)
        
    return mask.bool()


class LatentPerceptualLoss(nn.Module):
    def __init__(self, ae_model):
        super().__init__()
        self.post_vq_conv = ae_model.post_vq_conv
        self.decoder = ae_model.decoder
        
        # Freeze
        self.post_vq_conv.eval()
        self.decoder.eval()
        for p in self.post_vq_conv.parameters(): p.requires_grad = False
        for p in self.decoder.parameters(): p.requires_grad = False

    def _extract_features(self, h):
        features = []
        x = self.decoder.conv_first(h)
        
        x = self.decoder.mid_block.res1(x)
        x = self.decoder.mid_block.attn(x)
        x = self.decoder.mid_block.res2(x)
        features.append(x)
        
        for i, block in enumerate(self.decoder.conv_blocks):
            x = block.res1(x)
            x = block.res2(x)
            
            features.append(x) 
            
            x = block.up(x)
            
        return features

    def _compute_single_loss(self, z_p, z_t):
        """Computes loss for one batch item inside a checkpoint to save VRAM."""
        h_p = self.post_vq_conv(z_p)
        feat_pred = self._extract_features(h_p)
        
        with torch.no_grad():
            h_t = self.post_vq_conv(z_t)
            feat_target = self._extract_features(h_t)
            
        r1 = feat_pred[0].shape[-1] 
        loss_i = torch.tensor(0.0, device=z_p.device)
        
        for fp, ft in zip(feat_pred, feat_target):
            mask = remove_outliers_3d(fp.detach()).to(fp.device).float()
            
            mean = fp.mean(dim=(2, 3, 4), keepdim=True)
            std = fp.std(dim=(2, 3, 4), keepdim=True) + 1e-6
            
            fp_norm = (fp - mean) / std
            ft_norm = (ft - mean) / std
            
            rl = fp.shape[-1]
            omega_l = r1 / rl  
            
            diff = (fp_norm - ft_norm) * mask
            layer_loss = (diff ** 2).mean() * omega_l
            
            loss_i = loss_i + layer_loss
            
            # Free up memory
            del fp, ft, fp_norm, ft_norm, diff, mask
            
        return loss_i

    def forward(self, z_pred, z_target):
        """
        z_pred: Predicted latents from the diffusion model 
        z_target: Target latents 
        """
        self.post_vq_conv.eval()
        self.decoder.eval()
        
        batch_size = z_pred.shape[0]
        total_loss = torch.tensor(0.0, device=z_pred.device)
        
        total_loss = self._compute_single_loss(z_pred, z_target)
            
        return total_loss



#################################################################################
#                             Training Helper Functions                         #
#################################################################################

class EMA():
    def __init__(self, beta):
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

#################################################################################
#                                Sampling Routine                               # 
#################################################################################

@torch.no_grad()
def generate_samples(model, ae_model, diffusion, cfg, device, epoch, samples_dir):
        
    model.eval()
    ae_model.eval()
    
    cls_num = np.random.choice(list(range(0, cfg.dataset.num_classes)))
    volume_size = cfg.model.resolution
    
    img = torch.randn(1, cfg.model.volume_channels, *volume_size, device=device)
    y = torch.tensor([cls_num], device=device)
        
    input_numel = np.prod(volume_size)
    diffusion.set_timesteps(
        num_inference_steps=cfg.model.rf_steps, 
        device=device, 
        input_img_size_numel=input_numel
    )
    
    timesteps = diffusion.timesteps
    next_timesteps = torch.cat([timesteps[1:], torch.tensor([0.0], device=device)])
    
    for step_idx, (t, next_t) in enumerate(tqdm(zip(timesteps, next_timesteps), total=len(timesteps), desc="Sampling")):
        t_batch = t.expand(img.shape[0])
        v_pred = model(img, t_batch, y=y)
        img, _ = diffusion.step(v_pred, t, img, next_t)

    samples = img
    # Rescale back using codebook embeddings
    samples = (((samples + 1.0) / 2.0) * (ae_model.codebook.embeddings.max() -
                                          ae_model.codebook.embeddings.min())) + ae_model.codebook.embeddings.min()

    volume = ae_model.decode(samples, quantize=True)
    volume = volume.detach().squeeze(0).cpu()
    if volume.ndim == 3:
        volume = volume.unsqueeze(0)
    
    # Change intensity from [-1, 1] -> [0, 1]
    volume = (volume + 1.0) / 2.0
    volume = torch.clamp(volume, 0.0, 1.0)
    
    # Save generated sample
    # volume_path = os.path.join(samples_dir, f'{epoch}_{cls_num}.nii.gz')
    # tio.ScalarImage(tensor=volume).save(volume_path)
    
    # Log image to WandB
    volume_np = volume.squeeze(0).numpy()
    d, h, w = volume_np.shape
    axial_slice = np.rot90(volume_np[d // 2, :, :])     
    coronal_slice = np.rot90(volume_np[:, h // 2, :]) 
    sagittal_slice = np.rot90(volume_np[:, :, w // 2])

    combined_image = np.concatenate([axial_slice, coronal_slice, sagittal_slice], axis=1)

    if wandb.run is not None:
        wandb.log({
            "generated_image": wandb.Image(
                combined_image, 
                caption=f"Epoch {epoch} | Axial, Coronal, Sagittal (Class {cls_num})"
            )
        }, commit=False)

#################################################################################
#                                  Training Loop                                # 
#################################################################################

def main(cfg_path: str):
    cfg = OmegaConf.load(cfg_path)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    
    set_seed(cfg.model.seed)
    device = torch.device("cuda")
    
    # Setup directories 
    os.makedirs(cfg.model.default_root_dir, exist_ok=True)
    experiment_index = len(glob(f"{cfg.model.default_root_dir}/*")) 
    experiment_dir = f"{cfg.model.default_root_dir}/{experiment_index:03d}-{cfg.model.model_name}"
    samples_dir = f"{experiment_dir}/samples" 
    os.makedirs(samples_dir, exist_ok=True)
    
    # Initialize Wandb
    wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.run_name,
        config=cfg_dict,
        dir=cfg.model.default_root_dir
    )

    # Initialize Models
    model = BiFlowNet(
        dim=cfg.model.model_dim,
        dim_mults=list(cfg.model.dim_mults),
        channels=cfg.model.volume_channels,
        init_kernel_size=3,
        cond_classes=cfg.dataset.num_classes, 
        learn_sigma=False,
        use_sparse_linear_attn=list(cfg.model.use_attn),
        vq_size=cfg.model.vq_size,
        downsample_ratio=cfg.model.downsample_ratio,
        DiT_num_heads=cfg.model.dit_num_heads,
        DiT_attn_dim_head=cfg.model.dit_attn_dim_head,
        resnet_groups=cfg.model.resnet_groups,
        num_mid_DiT=cfg.model.num_dit,
        res_condition=False,
        patch_size=cfg.model.patch_size
    ).to(device)
    
    wandb.watch(model, log="all", log_freq=cfg.model.log_every)
    
    ema = EMA(0.9995)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad = False

    if cfg.model.AE_ckpt and os.path.exists(cfg.model.AE_ckpt):
        AE = patchvolumeAE.load_from_checkpoint(cfg.model.AE_ckpt).to(device)
        AE.eval()
        for p in AE.parameters():
            p.requires_grad = False
    else:
        raise FileNotFoundError(f"AutoEncoder checkpoint not found at {cfg.model.AE_ckpt}")

    diffusion = OTRFlowScheduler(
        num_train_timesteps=cfg.model.timesteps,
        use_discrete_timesteps=True,
        sample_method=cfg.model.time_sampling_method,   
        use_timestep_transform=False,  
        transform_scale=1,  
        base_img_size_numel=cfg.model.resolution[0]**3,    
        spatial_dim=3
    )

    # Setup Data
    train_dataset = Singleres_dataset(
        root_dir=cfg.dataset.root_dir, 
        train_path=cfg.dataset.train_path, 
        resolution=list(cfg.model.resolution), 
        generate_latents=cfg.model.generate_latents,
        is_image=cfg.model.is_image
    )
    train_dataloader = DataLoader( 
        train_dataset, 
        batch_size=cfg.model.OT_batch_size, 
        num_workers=cfg.model.num_workers, 
        shuffle=True,
        drop_last=True,
        pin_memory=True
    )
    
    val_dataset = Singleres_dataset(
        root_dir=cfg.dataset.root_dir, 
        train_path=cfg.dataset.val_path, 
        resolution=list(cfg.model.resolution), 
        generate_latents=cfg.model.generate_latents,
        is_image=cfg.model.is_image
    )
    val_dataloader = DataLoader(
        val_dataset, 
        batch_size=cfg.model.batch_size, 
        num_workers=cfg.model.num_workers, 
        shuffle=False,
        pin_memory=True
    )

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=cfg.model.lr, 
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=cfg.model.lr_warmup_steps
    )
    scaler = GradScaler(enabled=(cfg.model.precision in [16, "16", "16-mixed"]))
    
    
    LPL_weight = cfg.model.LPL_weight
    percept_snr_threshold = cfg.model.percept_snr_threshold
    perceptual_loss_fn = LatentPerceptualLoss(AE)
    perceptual_loss_fn.eval()
    
    for p in perceptual_loss_fn.parameters():
        p.requires_grad = False

    # State Variables
    start_epoch = 0
    step_tracker = 0
    step_start_ema = 2000
    update_ema_every = 1
    best_val_loss = float('inf')
    
    best_checkpoints = []


    # Optionally Resume Checkpoint
    if cfg.model.ckpt and os.path.exists(cfg.model.ckpt):
        print(f'Resuming from checkpoint: {cfg.model.ckpt}')
        loc = 'cuda'
        checkpoint = torch.load(cfg.model.ckpt, map_location=loc)
        
        # Adjust for DDP module wrapping prefix if needed
        model_state = checkpoint['model_state_dict']
        
        model.load_state_dict(model_state)
        
        ema_model.load_state_dict(checkpoint['ema_model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch']
        step_tracker = checkpoint['step_tracker']
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        

    # Training Loop
    for epoch in range(start_epoch, cfg.model.max_epochs):
        model.train()
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch}/{cfg.model.max_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            z, path, y, res = batch
            z = z.to(device)
            y = y.to(device)
            
            
            t = diffusion.sample_timesteps(z)
            noise = torch.randn_like(z)
            noisy_z, matched_noise = diffusion.add_noise(original_samples=z, noise=noise, timesteps=t)
            target = z - matched_noise
            
            # Shuffle matched pairs
            perm = torch.randperm(z.shape[0], device=device)
            z, noisy_z, target, t, y = z[perm], noisy_z[perm], target[perm], t[perm], y[perm]

            chunk_v_losses = []
            chunk_LPL_losses = []
            chunk_losses = []
            
            # Train on the real batch size 
            batch_size = cfg.model.batch_size
            for i in range(0, z.shape[0], batch_size):
                z_chunk       = z[i : i + batch_size]
                noisy_z_chunk = noisy_z[i : i + batch_size]
                target_chunk  = target[i : i + batch_size]
                t_chunk       = t[i : i + batch_size]
                y_chunk       = y[i : i + batch_size]
                
                optimizer.zero_grad()
                
                # Forward Pass
                with autocast(device_type="cuda", enabled=scaler.is_enabled()):
                    v_pred = model(noisy_z_chunk, t_chunk, y=y_chunk)
                    
                    if cfg.model.loss_type == 'l1':
                        v_loss = F.l1_loss(v_pred.float(), target_chunk.float())
                    elif cfg.model.loss_type == 'smooth_l1':
                        v_loss = F.smooth_l1_loss(v_pred.float(), target_chunk.float())
                    elif cfg.model.loss_type == 'l2':
                        v_loss = F.mse_loss(v_pred.float(), target_chunk.float())
                    
                    t_norm = t_chunk.float() / diffusion.num_train_timesteps        
                    z_pred = (t_norm.view(-1, 1, 1, 1, 1)) * v_pred + noisy_z_chunk
                    
                    LPL_loss = torch.tensor(0.0, device=device)
                    percept_loss = torch.tensor(0.0, device=device)
                    
                    if step_tracker >= cfg.model.percept_start_step:
            
                        signal_scale = 1.0 - t_norm
                        noise_scale = t_norm + 1e-8 
                        snr = (signal_scale / noise_scale) ** 2
                        
                        if percept_snr_threshold > 0.0:
                            percept_mask = (snr.view(-1) >= percept_snr_threshold) 
                            valid_indices = torch.nonzero(percept_mask, as_tuple=True)[0]
                            
                            if len(valid_indices) > 0:
                                z_pred_valid = z_pred[valid_indices]
                                z_valid = z_chunk[valid_indices]
                                
                                LPL_loss = perceptual_loss_fn(z_pred_valid, z_valid)
                                percept_loss = LPL_weight * LPL_loss
                            else:
                                percept_loss = (z_pred.sum() * 0.0)
                                LPL_loss = torch.tensor(0.0, device=device)
                        else:
                            LPL_loss = perceptual_loss_fn(z_pred, z_chunk)
                            percept_loss = LPL_weight * LPL_loss
                        
                        
                    
                    loss = v_loss + percept_loss
                                
                    

                # Backward and Optimize
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                
                # EMA Update
                if step_tracker % update_ema_every == 0:
                    if step_tracker < step_start_ema:
                        ema_model.load_state_dict(model.state_dict(), strict=True)
                    else:
                        ema.update_model_average(ema_model, model)
                
                step_tracker += 1
                chunk_losses.append(loss.detach())
                chunk_v_losses.append(v_loss.detach())
                chunk_LPL_losses.append(LPL_loss.detach())
                
                if step_tracker % cfg.model.log_every == 0:
                    wandb.log({
                        "train/step_loss": loss.item(),
                        "train/step_v_loss": v_loss.item(),
                        "train/step_LPL_loss": LPL_loss.item(),
                        "train/lr": optimizer.param_groups[0]['lr'],
                        "train/grad_scale": scaler.get_scale(),
                        "step": step_tracker
                    })

            # Averaged loss over the large OT batch 
            avg_loss = torch.stack(chunk_losses).mean()
            avg_v_loss = torch.stack(chunk_v_losses).mean()
            avg_LPL_loss = torch.stack(chunk_LPL_losses).mean()
            
            pbar.set_postfix({"loss": f"{avg_loss.item():.4f}"})
            wandb.log({
                "train/loss": avg_loss.item(),
                "train/v_loss": avg_v_loss.item(),
                "train/LPL_loss": avg_LPL_loss.item()
            }, commit=True)
                
        # Validation
        model.eval()
        val_v_loss_total = 0.0
        val_LPL_loss_total = 0.0
        val_loss_total = 0.0
        val_ema_loss_total = 0.0
        val_steps = 0
        
        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validating"):
                z, path, y, res = batch
                z = z.to(device)
                y = y.to(device)
                
                t = diffusion.sample_timesteps(z)
                noise = torch.randn_like(z)
                noisy_z, matched_noise = diffusion.add_noise(z, noise, t)
                target = z - matched_noise
                
                with autocast(device_type="cuda", enabled=scaler.is_enabled()):
                    v_pred = model(noisy_z, t, y=y)
                    v_ema = ema_model(noisy_z, t, y=y)
                    
                    if cfg.model.loss_type == 'l1':
                        v_loss = F.l1_loss(v_pred.float(), target.float())
                        ema_loss = F.l1_loss(v_ema.float(), target.float())
                    elif cfg.model.loss_type == 'smooth_l1':
                        v_loss = F.smooth_l1_loss(v_pred.float(), target.float())
                        ema_loss = F.smooth_l1_loss(v_ema.float(), target.float())
                    elif cfg.model.loss_type == 'l2':
                        v_loss = F.mse_loss(v_pred.float(), target.float())
                        ema_loss = F.mse_loss(v_ema.float(), target.float())
                    
                    t_norm = t.float() / diffusion.num_train_timesteps        
                    z_pred = (t_norm.view(-1, 1, 1, 1, 1)) * v_pred + noisy_z
                    
                    LPL_loss = torch.tensor(0.0, device=device)
                    percept_loss = torch.tensor(0.0, device=device)
                    
                    if step_tracker >= cfg.model.percept_start_step:
            
                        signal_scale = 1.0 - t_norm
                        noise_scale = t_norm + 1e-8 
                        snr = (signal_scale / noise_scale) ** 2
                        
                        if percept_snr_threshold > 0.0:
                            percept_mask = (snr.view(-1) >= percept_snr_threshold) 
                            valid_indices = torch.nonzero(percept_mask, as_tuple=True)[0]
                            
                            if len(valid_indices) > 0:
                                z_pred_valid = z_pred[valid_indices]
                                z_valid = z[valid_indices]
                                
                                LPL_loss = perceptual_loss_fn(z_pred_valid, z_valid)
                                percept_loss = LPL_weight * LPL_loss
                            else:
                                percept_loss = (z_pred.sum() * 0.0)
                                LPL_loss = torch.tensor(0.0, device=device)
                        else:
                            LPL_loss = perceptual_loss_fn(z_pred, z)
                            percept_loss = LPL_weight * LPL_loss
                        
                        
                    
                    loss = v_loss + percept_loss
                    
                val_loss_total += loss.item()
                val_v_loss_total += v_loss.item()
                val_LPL_loss_total += LPL_loss.item()
                val_ema_loss_total += ema_loss.item()
                val_steps += 1
                
        val_loss_avg = val_loss_total / val_steps
        val_v_loss_avg = val_v_loss_total / val_steps
        val_LPL_loss_avg = val_LPL_loss_total / val_steps
        val_ema_loss_avg = val_ema_loss_total / val_steps

        wandb.log({
            "val/loss": val_loss_avg,
            "val/v_loss": val_v_loss_avg,
            "val/LPL_loss": val_LPL_loss_avg,
            "val_ema/v_loss": val_ema_loss_avg,
            "epoch": epoch
        })
            
        # --- Saving Checkpoints ---
        state_dict = {
            'epoch': epoch + 1,
            'step_tracker': step_tracker,
            'model_state_dict': model.state_dict(),
            'ema_model_state_dict': ema_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_val_loss': min(best_val_loss, val_loss_avg)
        }
        
        # Save checkpoint
        if epoch % 50 == 0 or epoch == cfg.model.max_epochs-1:
            torch.save(state_dict, os.path.join(experiment_dir, f"epoch_{epoch}.ckpt"))
        
        # Save best checkpoint (up to 3)
        if len(best_checkpoints) < 3 or val_loss_avg < best_checkpoints[-1][0]:
            best_ckpt_name = f"best-checkpoint-{epoch:02d}-{val_loss_avg:.4f}.ckpt"
            best_ckpt_path = os.path.join(experiment_dir, best_ckpt_name)
            torch.save(state_dict, best_ckpt_path)
            
            best_checkpoints.append((val_loss_avg, best_ckpt_path))
            best_checkpoints.sort(key=lambda x: x[0])
            
            # If we have more than 3, delete the one with the highest loss 
            if len(best_checkpoints) > 3:
                worst_loss, worst_ckpt_path = best_checkpoints.pop(-1)
                if os.path.exists(worst_ckpt_path):
                    os.remove(worst_ckpt_path)
            
            best_val_loss = best_checkpoints[0][0]
    
        # Sampling 
        if epoch % cfg.model.ckpt_every_epochs == 0:
            generate_samples(ema_model, AE, diffusion, cfg, device, epoch, samples_dir)
            
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to the YAML config file")
    args = parser.parse_args()
    wandb.login(key='my_key')
    main(args.config)
