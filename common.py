import  os
import  yaml
import  torch
import  pickle
import  argparse
from    tools.util         import EasyDict

from    train.loss         import parsing_loss_param

from    train.callbacks    import DatasetCallbacks, ModelCallbacks, LossCallbacks

from    train.dataset      import IMAvatarDataset, InstaDataset

from    typing  import Tuple, Union, Optional, List, Dict, Any

from    train.metrics      import (
            PSNR_Meter,
            LPIPS_Meter,
            L1_Meter,
            L2_Meter,
            SSIM_Meter
)

# ------------------------------------------------------------------------------- #
def load_config(config_path: str, overrides: dict) -> EasyDict:
    """Load configuration file and apply overrides."""
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    cfg = EasyDict(config)
    cfg.update(overrides)
    return cfg

# ------------------------------------------------------------------------------- #
def construct_datasets(opt: argparse.Namespace, cfg: EasyDict, mode: str="both") -> Union[Tuple[EasyDict, str], Any]: #初始化训练集和测试集
    """Initialize training and testing datasets."""

    if any(substring in opt.root_path for substring in ['imavatar']):
        dataset_name    = 'imavatar'
    elif any(substring in opt.root_path for substring in ['4dface']):
        dataset_name    = '4dface'
    elif any(substring in opt.root_path for substring in ['insta', 'debug']):
        dataset_name    = 'insta'
    else:
        raise ValueError("dataset type is invalid, check root path")

    dataset_common_params = {
        'root_path':                opt.root_path,
        'img_res':                  [512, 512],
        'use_mean_expression':      True,
        'use_var_expression':       True,
        'background_color':         cfg.bg_color,
        'is_flashavatar':           opt.model_name == 'FlashAvatar'
    }
    train_dataset = DatasetCallbacks[dataset_name](mode="train", **dataset_common_params)  # 构造训练集
    test_dataset = DatasetCallbacks[dataset_name](mode="test", **dataset_common_params)  # 构造测试集

    n_shape     = train_dataset.n_shape # FLAME shape 参数维度
    n_exp       = train_dataset.n_exp   # FLAME expression 参数维度
    type_name   = train_dataset.type_name  # 数据集类型名称
    optimize_tracking = train_dataset.optimize_tracking  # 是否优化 tracking

    for key in ['dataset', 'model']:
        cfg_section = cfg[key]
        cfg_section.update({ # 添加 FLAME 相关参数
            'n_shape':      n_shape, # shape参数数量
            'n_exp':        n_exp,  # expression参数数量
            'dataset_type': type_name  # 数据集类型
        })
        cfg[key] = cfg_section

    cfg.update({ # 更新顶层 config
        'n_shape':  n_shape,
        'n_exp':    n_exp,
        'optimize_tracking': optimize_tracking
    })
    # 根据 mode 返回不同数据集
    if mode == "train":  # 只返回训练集
        return EasyDict({"train": train_dataset}), dataset_name
    elif mode == "test":  # 只返回测试集
        return EasyDict({"test": test_dataset}), dataset_name
    elif mode == "both":  # 同时返回训练和测试集
        return EasyDict({
            "train": train_dataset,
            "test": test_dataset
        }), dataset_name
    else:
        raise NotImplementedError(f'Unknown mode: {mode}')
    
# ------------------------------------------------------------------------------- #
def construct_model( #根据给定的配置和选项初始化 Avatar 模型。
    opt: argparse.Namespace, cfg_model: EasyDict,
    canonical_pose: float,
    dataset: Union[IMAvatarDataset, InstaDataset] = None,
    identity_dict:  dict = None
) -> torch.nn.Module:
    """
    Initialize a model based on the given options and configuration.
    """
    if dataset is not None: #优先使用 dataset 提取信息
        shape_params            = dataset.shape_params # FLAME shape 参数
        img_res                 = dataset.img_res  # 图像分辨率 [H, W]
        canonical_expression    = dataset.mean_expression  # canonical 表情
    elif identity_dict is not None: #如果没有 dataset，则使用 identity_dict
        shape_params            = identity_dict['shape_params']
        img_res                 = identity_dict['img_res']
        canonical_expression    = identity_dict['canonical_expression']
    else: # 如果两者都没有，则报错
        raise ValueError("Either 'dataset' or 'identity_dict' must be provided.")
    
    return ModelCallbacks[opt.model_name]( # 初始化模型 - 动态选择模型类（例如 FateAvatar / FlashAvatar / GaussianAvatar）
        shape_params            = shape_params,   # FLAME shape 参数
        img_res                 = img_res,  # 图像分辨率
        canonical_expression    = canonical_expression,  # canonical 表情
        canonical_pose          = canonical_pose,  # canonical pose
        background_color        = opt.bg_color,  # 背景颜色 black / white
        cfg_model               = cfg_model,   # 模型配置
        device                  = opt.device   # 模型所在设备（cpu / gpu）
    ).to(opt.device)

# ------------------------------------------------------------------------------- #
def save_identity_info(workspace: str, dataset: Union[IMAvatarDataset, InstaDataset]) -> None:
    """
    Save identity information of the train dataset to a file.
    """
    identity_dict = {  # 构造 identity 信息字典 这些都是与“身份(identity)”相关的静态信息
        'shape_params':             dataset.shape_params, # FLAME shape 参数
        'canonical_expression':     dataset.mean_expression,  # canonical expression
        'n_shape':                  dataset.n_shape, # FLAME shape 参数维度
        'n_exp':                    dataset.n_exp,   # FLAME expression 参数维度
        'camera_rotation':          dataset.fix_cam_rot, # 相机旋转修正矩阵
        'camera_translation':       dataset.data["world_mats"][0][:3, 3],   # 相机平移向量
        'camera_fovx':              dataset.fovx,   # 相机水平视场角
        'camera_fovy':              dataset.fovy,   # 相机垂直视场角
        'img_res':                  dataset.img_res,   # 图像分辨率
        'dataset_type':             dataset.type_name  # 数据集类型
    }
    os.makedirs(workspace, exist_ok=True)  # 创建 workspace 目录（如果不存在）
    with open(os.path.join(workspace, "identity_dict.pkl"), "wb") as f:  # 将 identity 信息保存为 pickle 文件
        pickle.dump(identity_dict, f)

# ------------------------------------------------------------------------------- #
def load_identity_info(
    opt: argparse.Namespace, 
    cfg: EasyDict, 
) -> dict:
    """
    Load the identity dictionary from a pickle file and update the configuration.
    """
    identity_dict_path = os.path.join(opt.workspace, 'identity_dict.pkl')
    with open(identity_dict_path, 'rb') as f:
        identity_dict = pickle.load(f)

    if identity_dict['dataset_type'] == 'insta':
        cfg.optimize_tracking = False
    elif identity_dict['dataset_type'] == 'imavatar':
        cfg.optimize_tracking = True
    else:
        raise ValueError(f"Unknown dataset type: {identity_dict['dataset_type']}")

    cfg.camera_rotation = identity_dict['camera_rotation']
    cfg.camera_translation = identity_dict['camera_translation']
    cfg.camera_fovx = identity_dict['camera_fovx']
    cfg.camera_fovy = identity_dict['camera_fovy']

    # Update model-related values in cfg_model
    cfg_model   = cfg.model
    cfg_model.update({
        'n_shape':  identity_dict['n_shape'],
        'n_exp':    identity_dict['n_exp']
    })
    cfg.model   = cfg_model

    return identity_dict

# ------------------------------------------------------------------------------- #
def construct_loss(
    opt: argparse.Namespace, cfg_loss: EasyDict,
    dataset: Union[IMAvatarDataset, InstaDataset]
) -> torch.nn.Module:
    """
    Initialize the loss function based on the model name and configuration.
    """
    if opt.model_name == "MonoGaussianAvatar":
        cfg_loss.update(
            {
                "use_var_expression": True,
                "var_expression": dataset.var_expression.to(opt.device),
                "dataset_type": dataset.type_name,
            }
        )
    loss_param = parsing_loss_param(LossCallbacks[opt.model_name], cfg_loss)
    return LossCallbacks[opt.model_name](loss_param).to(opt.device)

# ------------------------------------------------------------------------------- #
def construct_metrics(device: torch.device) -> List[Any]:
    """
    Initialize evaluation metrics.
    """
    return [PSNR_Meter(), LPIPS_Meter(device=device), L1_Meter(), L2_Meter(), SSIM_Meter()]