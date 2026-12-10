import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import argparse

import numpy as np
import torchio as tio
from tqdm import tqdm
from omegaconf import OmegaConf

from diffusion_model.BiFlowNet import BiFlowNet
from AutoEncoder.model.PatchVolume import patchvolumeAE
from utils_OTFlowMatching import OTFMScheduler

def extract_ema_weights(checkpoint_path):
    """
    Extracts the EMA model weights.
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    
    ema_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('ema_model.'):
            # Strip the 'ema_model.' prefix
            new_key = key.replace('ema_model.', '')
            ema_state_dict[new_key] = value
            
    return ema_state_dict

def main(args):

    args.out_dir = f"{args.out_dir}_{args.sampler}"
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    cfg = OmegaConf.load(args.config)
    volume_size = cfg.model.resolution
    
    print(f"Loading models to {device}...")
    ae_model = patchvolumeAE.load_from_checkpoint(cfg.model.AE_ckpt).to(device)
    ae_model.eval()
    for p in ae_model.parameters():
        p.requires_grad = False

    model = BiFlowNet(
        dim=cfg.model.model_dim,
        dim_mults=list(cfg.model.dim_mults),
        channels=cfg.model.volume_channels,
        init_kernel_size=3,
        cond_classes= cfg.dataset.num_classes,
        learn_sigma=False,
        use_sparse_linear_attn=list(cfg.model.use_attn),
        vq_size=cfg.model.vq_size,
        downsample_ratio=cfg.model.downsample_ratio,
        DiT_num_heads=cfg.model.dit_num_heads,
        resnet_groups=cfg.model.resnet_groups,
        num_mid_DiT=cfg.model.num_dit,
        res_condition=False,
        patch_size=cfg.model.patch_size
    ).to(device)
    
    # Extract EMA weights and load into model
    ema_weights = extract_ema_weights(args.ckpt)
    model.load_state_dict(ema_weights, strict=True)
    model.eval()

    input_numel = np.prod(volume_size)
    # Initialize sampler
    scheduler = OTFMScheduler(
        num_train_timesteps=1000,
        use_discrete_timesteps=True,  
        sample_method='uniform',   
        use_timestep_transform=False,   
        base_img_size_numel=input_numel,    
        spatial_dim=3
    )
    
    print(f"Starting generation of {args.num_samples} samples for class {args.class_idx}...")
        
    with torch.no_grad():
        for i in tqdm(range(args.num_samples), desc=f"Total Progress (Class {args.class_idx})"):
            z = torch.randn(1, cfg.model.volume_channels, *volume_size, device=device)
            y = torch.tensor([args.class_idx], device=device)
            
            input_numel = np.prod(volume_size)
            scheduler.set_timesteps(
                num_inference_steps=args.steps, 
                device=device, 
                input_img_size_numel=input_numel
            )
            
            timesteps = scheduler.timesteps
            next_timesteps = torch.cat([
                timesteps[1:],
                torch.tensor([0.0], device=device)
            ])

            # Heun solver (Predictor-Corrector)
            for t, next_t in tqdm(zip(timesteps, next_timesteps), total=len(timesteps), desc=f"Sample {i+1} [Heun steps]", leave=False):
                
                # Euler step 
                t_batch = t.expand(z.shape[0])
                v_pred = model(z, t_batch, y=y)
                z_euler, _ = scheduler.step_heun(v_pred, t, z, next_t)

                
                if next_t > 0:
                    next_t_batch = next_t.expand(z.shape[0])
                    v_pred_next = model(z_euler, next_t_batch, y=y)
                    z, _ = scheduler.step_heun(
                        v_pred,
                        t,
                        z,
                        next_t,
                        next_model_output=v_pred_next,
                    )
                else:
                    z = z_euler

            # Un-normalize the latents based on AE codebook
            samples = (((z + 1.0) / 2.0) * (ae_model.codebook.embeddings.max() - ae_model.codebook.embeddings.min())) + ae_model.codebook.embeddings.min()

            # Decode the latents into a MRI volume
            volume = ae_model.decode(samples, quantize=True)
            volume = volume.detach().squeeze(0).cpu()
            
            if volume.ndim == 3:
                volume = volume.unsqueeze(0)
            
            # Normalize to [0, 1]
            volume = (volume + 1.0) / 2.0
            volume = torch.clamp(volume, 0.0, 1.0)
            
            if args.sampler == "ddpm":
                base_filename = f"sample_{i+1:03d}_class_{args.class_idx}_{args.sampler}"
            else:
                base_filename = f"sample_{i+1:03d}_class_{args.class_idx}_{args.sampler}_{args.steps}steps"
                
            if args.save_format == "image":
                out_path = os.path.join(args.out_dir, f"{base_filename}.nii.gz")
                tio.ScalarImage(tensor=volume).save(out_path)
                
            elif args.save_format == "tensor":
                out_path = os.path.join(args.out_dir, f"{base_filename}.pt")
                torch.save(volume, out_path)
            
    print(f"Done! Samples saved to {args.out_dir}")

def parse_args():
    parser = argparse.ArgumentParser(description="Sample 3D volumes using OT-FM")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to the trained .ckpt file")
    parser.add_argument("--out-dir", type=str, default="./generated_samples", help="Output directory")
    parser.add_argument("--num-samples", type=int, default=300, help="Number of images to generate")
    parser.add_argument("--class-idx", type=int, default=2, help="Class condition to generate")
    parser.add_argument("--steps", type=int, default=100, help="Number of inference steps")
    parser.add_argument("--save-format", type=str, choices=["image", "tensor"], default="image", help="Save format: 'image' (.nii.gz) or 'tensor' (.pt)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    return args
    
if __name__ == "__main__":
    args = parse_args()
    main(args)