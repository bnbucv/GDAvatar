# GDAvatar: Geometry-Guided Dynamic Gaussian Head Avatars from Monocular Videos

<div align="center">
  <br>

[Project Page](https://bnbucv.github.io/GDAvatar/) / [Paper](#) / [Video](#)

</div>

## Overview

We propose a geometry-guided dynamic Gaussian framework for high-fidelity head avatar reconstruction from monocular videos. In the geometry stage, vertex-bound Gaussians are employed to refine personalized canonical head geometry. In the appearance stage, triangle-bound Gaussians model dynamic Gaussian attribute offsets through adaptive attention fusion of canonical and dynamic features, capturing fine-grained expression-dependent appearance details. Furthermore, a continuous editable Gaussian map is constructed to enable flexible and high-quality texture editing.

<div align="center">
  <img src="media/frame.png" width="100%">
</div>

## Setup

### [1. Installation](doc/installation.md)

### [2. Download](doc/download.md)


## Usage

Train the head avatar from monocular video using the following command:

```
python train_mono_avatar.py \
    --model_name <MODEL_NAME> \
    --config <CONFIG_PATH> \ 
    --root_path <DATASET_PATH> \
    --workspace <EXP_DIR> \
    --name <EXP_NAME>
    [--resume]
```

- `--model_name`

  The head avatar reconstruction methods we provide are: `["FateAvatar", "GaussianAvatars", "FlashAvatar", "SplattingAvatar", "MonoGaussianAvatar"]`.

- `--config`

  The configuration files can be found in the `./config`, where we provide YAML files for each method.

- `--root_path`

  The dataset path, please ensure that the path string includes `imavatar` or `insta` to specify which dataset type to be loaded.

- `--workspace`

  The experiment save path. Training logs, snapshots, checkpoints, and various media will be organized under this directory.

- `--name`

​	The identifier for each experiment.

- `--resume`

​	Enable to train from existing checkpoint from `workspace`.



Perform neural baking on the trained head avatar using the following command:

```
python train_neural_baking.py \
    --config <CONFIG_PATH> \ 
    --root_path <DATASET_PATH> \
    --workspace <EXP_DIR> \
    --name <EXP_NAME> \
    [--use_full_head_resume]
```

> [!NOTE]
> Neural baking is only available in `FateAvatar`.

- `--use_full_head_resume`

  If is True, it will bake the checkpoint processed through completion framework from `--workspace`.

A training example is shown below:

```bash
MODEL_NAME="FateAvatar"
CONFIG_PATH="./config/fateavatar.yaml"
DATASET_PATH="./data/insta/bala"
EXP_DIR="./workspace/insta/bala"
EXP_NAME="fateavatar_insta_bala"

python train_mono_avatar.py --model_name $MODEL_NAME --config $CONFIG_PATH --root_path $DATASET_PATH \
    --workspace $EXP_DIR --name $EXP_NAME


python train_neural_baking.py --config $CONFIG_PATH --root_path $DATASET_PATH \
    --workspace $EXP_DIR --name $EXP_NAME
```

For the baked avatar, we provide a script for textural editing. You can also customize additional editing items in `./edit_assets`:

```
python avatar_edit_baked.py \
    --config <CONFIG_PATH> \ 
    --root_path <DATASET_PATH> \
    --workspace <EXP_DIR> \
    --name <EXP_NAME> \
    [--use_full_head_resume]
```

- `--use_full_head_resume`

  If is True, it will edit on the **baked** full-head checkpoint from `--workspace`.

We also provide a script for cross-reenactment:

```
python avatar_reenact.py \
    --config <CONFIG_PATH> \
    --model_name <MODEL_NAME> \
    --root_path <ROOT_PATH>
    --dst_path <DATASET_PATH> \
    --workspace <EXP_DIR> \
    --name <EXP_NAME> \
```

- `--root_path`:
  
  Path to the source head avatar dataset.

- `--dst_path`:

  Path to the target head avatar dataset.

> [!NOTE]
> Cross-reenactment can only be supported between source and target head avatars from the **same dataset type**.


## Cite

If you find our paper or code useful in your research, please cite with the following BibTex entry:

```bibtex
@inproceedings{zhang2025fate,
      title={FATE: Full-head Gaussian Avatar with Textural Editing from Monocular Video}, 
      author={Zhang, Jiawei and Wu, Zijian and Liang, Zhiyang and Gong, Yicheng and Hu, Dongfang and Yao, Yao and Cao, Xun and Zhu, Hao},
      booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition}
      year={2025},
}
```

Contact at jiaweizhang DOT fufu AT gmail DOT com for questions, comments and reporting bugs, or open a GitHub issue.
