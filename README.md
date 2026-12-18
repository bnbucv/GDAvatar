# GDAvatar: Geometry-Guided Dynamic Gaussian Head Avatars from Monocular Videos

<div align="center">
  <br>

[Project Page](https://bnbucv.github.io/GDAvatar/) / [Paper](#) / [Video](#)

</div>

## Overview

Our framework consists of three stages. (A) Canonical Geometry Optimization employs vertex-bound Gaussians, and GeoNet predicts vertex offsets to personalize the canonical mesh. (B) Dynamic Appearance Modeling employs triangle-bound Gaussians, where a UV Offset Branch predicts Gaussian attribute offsets by integrating canonical priors and dynamic features. The two stages A and B are optimized progressively for high-fidelity avatar reconstruction. (C) Editable Gaussian Map Construction builds a continuous UV attribute map to support flexible appearance editing.

<div align="center">
  <img src="media/frame.png" width="100%">
</div>

## Setup

### [1. Installation](doc/installation.md)

### [2. Download](doc/download.md)


## Usage

### Configuration

Before running the scripts, specify the dataset paths, GPU device, 
and workspace according to your environment.

| Argument | Description |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | GPU device ID. |
| `--model_name` | Avatar model name (`GDAvatar`). |
| `--config` | Path to the configuration file. |
| `--root_path` | Path to the source dataset. |
| `--dst_path` | Path to the target dataset for reenactment. |
| `--workspace` | Directory for saving or loading model checkpoints and results. |
| `--name` | Experiment name. |

### 1. Training

To reconstruct a personalized head avatar and generate an editable 
Gaussian representation, run:

```bash
bash run.sh
```

### 2. Rendering

To render a trained avatar using its original motion sequence, run:

```bash
bash render.sh
```

### 3. Cross-Identity Reenactment

To animate a trained source avatar using the motion of a target 
subject, run:

```bash
bash cross.sh
```

For rendering and reenactment, make sure that `--workspace` and 
`--name` match those used during training.


## Cite

If you find our paper or code useful in your research, please cite with the following BibTex entry:

```bibtex
@inproceedings{....
}
```

Contact at jiaweizhang DOT fufu AT gmail DOT com for questions, comments and reporting bugs, or open a GitHub issue.
