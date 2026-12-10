# 3D-MedFlow: Self-Guided Latent Diffusion with Optimal Transport Flow Matching for 3D Brain MRI Synthesis

Official PyTorch implementation of the paper **3D-MedFlow: Self-Guided Latent Diffusion with Optimal Transport Flow Matching for 3D Brain MRI Synthesis** 

<p align="center">
  <img src="assets/all_planes.gif" alt="3D Orthogonal Views" />
</p>

## Paper Abstract
Synthetic medical image generation, with latent diffusion models emerging as a leading approach, has become an important strategy to address data scarcity and privacy concerns. However, fast generation of high-quality images remains a challenge.
We propose 3D-MedFlow, a latent diffusion framework for 3D brain MRI synthesis that replaces the denoising diffusion probabilistic model (DDPM) formulation with optimal transport flow matching (OT-FM) and incorporates the latent perceptual loss (LPL), a decoder-based perceptual loss, into the training objective. OT-FM enables faster sampling while preserving image quality, whereas LPL encourages alignment between the intermediate decoder features extracted from predicted and ground-truth latent representations.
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
