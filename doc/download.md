# Data Download and Preparation

## 1. Download Datasets

The data preparation pipeline supports the INSTA and IMAvatar data formats.

| Dataset | Source |
| --- | --- |
| INSTA | [Official Repository](https://github.com/Zielon/INSTA) |
| PointAvatar | [Official Repository](https://github.com/zhengyuf/PointAvatar) |
| NerFace | [Official Repository](https://github.com/gafniguy/4D-Facial-Avatars) |

For the IMAvatar preprocessing pipeline, please refer to the [IMAvatar repository](https://github.com/zhengyuf/IMavatar).

## 2. Download Preprocessed Examples

FateAvatar provides preprocessed examples for two subjects: `bala` (INSTA) and `yufeng` (IMAvatar).

[Download Preprocessed Data](https://box.nju.edu.cn/f/5a502b0628bb477b8618/)

## 3. Organize the Dataset

Place the downloaded and preprocessed data in the `data` directory under the repository root:

```text
data/
├── insta/
│   ├── bala/
│   ├── obama/
│   └── ...
└── imavatar/
    ├── yufeng/
    ├── person1/
    └── ...
```

Each subject should follow the corresponding data format:

- [INSTA data format](https://github.com/zjwfufu/FateAvatar/blob/130e3d00e4f8d6d512c792d141f109cb6f5d5da2/train/dataset.py#L336)
- [IMAvatar data format](https://github.com/zjwfufu/FateAvatar/blob/130e3d00e4f8d6d512c792d141f109cb6f5d5da2/train/dataset.py#L127)

## 4. Preprocess Custom Data (Optional)

- **IMAvatar:** Use [face parsing](https://github.com/zllrunning/face-parsing.PyTorch) to remove clothing from the foreground masks.
- **INSTA:** Modify the [transformation script](https://github.com/Zielon/INSTA/blob/3dc6f865e36c7a64632b85f99cc170891e51d44a/scripts/transforms.py#L44) to export FLAME-related attributes.

For details on tracking and preprocessing, please refer to the corresponding dataset repositories.
