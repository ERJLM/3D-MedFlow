# 3D-MedFlow: Self-Guided Latent Diffusion with Optimal Transport Flow Matching for 3D Brain MRI Synthesis

Official PyTorch implementation of the paper **3D-MedFlow: Self-Guided Latent Diffusion with Optimal Transport Flow Matching for 3D Brain MRI Synthesis** 

<p align="center">
  <img src="assets/all_planes.gif" alt="3D Orthogonal Views" />
</p>

## Paper Abstract
Latent diffusion models have emerged as a leading approach to 3D medical image synthesis, with the potential to address challenges such as data scarcity and privacy concerns. However, sampling efficiency and synthetic image quality remain challenges that are often addressed separately.
We propose 3D-MedFlow, a framework for 3D medical image synthesis that replaces the denoising diffusion probabilistic model (DDPM) formulation with optimal transport flow matching (OT-FM) and adds a decoder-based latent perceptual loss (LPL) to the training objective. OT-FM enables faster sampling while preserving image quality. The LPL encourages fidelity by penalizing differences between the intermediate features that the pretrained decoder extracts from predicted and ground-truth latent representations.
In experiments on 3D brain MRI, we observe that 3D-MedFlow matches the Fréchet Inception Distance (FID) and Maximum Mean Discrepancy (MMD) of the 3D MedDiffusion baseline while achieving a sampling speedup of more than $94\times$. With a larger sampling budget, 3D-MedFlow achieves $50\%$ lower FID and $60\%$ lower MMD than the baseline and generates more diverse samples, all while retaining a $10\times$ sampling speedup.


<p align="center">
  <img src="assets/3D-MedFlow-overview.png" alt="3D-MedFlow overview" />
</p>


## Installation
```
## Clone this repo
git clone https://github.com/ERJLM/3D-MedFLow


# Setup the environment
conda create -n 3DMedFlow python=3.11

conda activate 3DMedFlow

pip install -r requirements.txt

```

## Training 
### PatchVolume Autoencoder — Stage 1


```
## 4x compression
python train/train_PatchVolume.py --config config/PatchVolume_4x.yaml

## 8x compression
python train/train_PatchVolume.py --config config/PatchVolume_8x.yaml
```


### PatchVolume Autoencoder — Stage 2

```
## 4x compression
python train/train_PatchVolume_stage2.py --config config/PatchVolume_4x_s2.yaml

## 8x compression
python train/train_PatchVolume_stage2.py --config config/PatchVolume_8x_s2.yaml
```


### Encode the Images to latents 
```
python train/generate_latent_images.py 
```

### Diffusion 
```
python train/train_BiFlowNet.py --config config/BiFlow.yaml
```

### Sampling
python train/inference_BiFlowNet.py --config config/BiFlow.yaml


**Note:**   
Update the fields in the `config/*` files so the dataset related fields match your local paths.

## Acknowledgements
This repository builds upon [3DMedDiffusion](https://github.com/ShanghaiTech-IMPACT/3D-MedDiffusion), with some ideas from [generative-brain](https://github.com/Warvito/generative_brain) and [PixelGen](https://github.com/Zehong-Ma/PixelGen). 
