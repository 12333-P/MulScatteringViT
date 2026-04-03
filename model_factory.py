import torch.nn as nn
import torch
import importlib
from typing import Dict, Any
from pathlib import Path
from models.base_models import sn_MultiScatteringBase
from models.top_models import sn_MulViT

# --- 模型容器定义 ---
class MulScatteringViT(nn.Module):
    """组合前端散射变换和后端ViT的完整模型"""
    def __init__(self, frontend, backend):
        super().__init__()
        self.frontend = frontend
        self.backend = backend

    def forward(self, x):
        # 前端处理：获取散射系数
        S = self.frontend(x)
        # S可能是元组或列表，取决于前端实现
        if isinstance(S, (tuple, list)):
            S0, S1, S2 = S[0], S[1], S[2]
        else:
            # 假设S是字典或其他格式
            S0, S1, S2 = S['S0'], S['S1'], S['S2']

        # 后端处理：分类
        return self.backend(S0, S1, S2)

# --- 模型创建逻辑定义 ---
def _create_mulsn_vit(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """
    创建 mulsn_vit 模型结构 (前端: sn_MultiScatteringBase, 后端: sn_MulViT)
    """

    model_config = config['model']
    frontend_config = model_config['frontend']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])

    # --- 创建前端模型 ---
    frontend = sn_MultiScatteringBase(
        J=frontend_config['J'],
        L=frontend_config['L'],
        N=img_shape[1],
        M=img_shape[0],
        second_order=frontend_config['second_order'],
        initialization=frontend_config['initialization'],
        seed=config['training']['seed'],
        learnable=frontend_config['learnable'],
        lr_orientation=frontend_config['lr_orientation'],
        lr_scattering=frontend_config['lr_scattering'],
        monitor_filters=frontend_config['monitor_filters'],
        filter_video=frontend_config['filter_video'],
        parameterization=frontend_config['parameterization']
    )

    # --- 计算后端输入尺寸 ---
    def compute_padding(M, N, J):
        M_padded = ((M + 2 ** J) // 2 ** J + 1) * 2 ** J
        N_padded = ((N + 2 ** J) // 2 ** J + 1) * 2 ** J
        return M_padded, N_padded

    M, N = img_shape[0], img_shape[1] # 假设 img_shape 是 [H, W]
    backend_img_shape_M, backend_img_shape_N = compute_padding(M=M, N=N, J=frontend_config['J'])

    # --- 创建后端模型 ---
    backend = sn_MulViT(
        img_shape=(backend_img_shape_M, backend_img_shape_N),
        L=frontend_config['L'],
        J=frontend_config['J'],
        max_patch_size=backend_config['max_patch_size'],
        num_heads=backend_config['num_heads'],
        num_layers=backend_config['num_layers'],
        unit_embed_dim=backend_config['unit_embed_dim'],
        num_classes=config['training']['num_classes'],
        in_channels=config['training']['in_channels'],
        drop_rate=backend_config['drop_rate'],
        attn_drop_rate=backend_config['attn_drop_rate'],
        drop_path_rate=backend_config['drop_path_rate']
    )
    frontend = torch.compile(frontend, mode="reduce-overhead")
    # --- 组合模型并移动到设备 ---
    model = MulScatteringViT(frontend, backend)
    model = model.to(device)
    return model

# --- 模型容器定义 ---
class ScatteringModel(nn.Module):
    """组合前端散射变换和后端模型的完整模型"""
    def __init__(self, frontend, backend):
        super().__init__()
        self.frontend = frontend
        self.backend = backend

    def forward(self, x):
        # 前端处理：获取散射系数
        S = self.frontend(x)
        # 后端处理：分类
        return self.backend(S)

# --- 模型创建逻辑定义 ---
def _create_sn_vit(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import sn_ViT 
    from models.base_models import sn_ScatteringBase

    model_config = config['model']
    frontend_config = model_config['frontend']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])

    # --- 创建前端模型 ---
    frontend = sn_ScatteringBase(
        J=frontend_config['J'],
        L=frontend_config['L'],
        N=img_shape[1],
        M=img_shape[0],
        second_order=frontend_config['second_order'],
        initialization=frontend_config['initialization'],
        seed=config['training']['seed'],
        learnable=frontend_config['learnable'],
        lr_orientation=frontend_config['lr_orientation'],
        lr_scattering=frontend_config['lr_scattering'],
        monitor_filters=frontend_config['monitor_filters'],
        filter_video=frontend_config['filter_video'],
        parameterization=frontend_config['parameterization']
    )

    # --- 计算后端输入尺寸 ---
    def compute_padding(M, N, J, L, second_order: bool, in_channel):
        M_padded = M // 2**J
        N_padded = N // 2**J
        if second_order:
            channel = (L * L * J * (J - 1) // 2) * in_channel
        else:
            channel = (L * L * J * (J - 1) // 2 + 1 + L * J) * in_channel
        return M_padded, N_padded, channel

    backend_img_shape_M, backend_img_shape_N, backend_inchannel = compute_padding(M=img_shape[1], 
                                                                                  N=img_shape[0], 
                                                                                  J=frontend_config['J'], 
                                                                                  L = frontend_config['L'], 
                                                                                  second_order = frontend_config['second_order'], 
                                                                                  in_channel = config['training']['in_channels']
                                                                                  )
    # --- 创建后端模型 ---
    backend = sn_ViT(
        in_channels=backend_inchannel,
        num_heads=backend_config['num_heads'],
        num_layers=backend_config['num_layers'],
        unit_embed_dim=backend_config['unit_embed_dim'],
        num_classes=config['training']['num_classes'],
        img_size=backend_img_shape_M,
        patch_size=backend_config['patch_size'],
        drop_rate=backend_config['drop_rate'],
        attn_drop_rate=backend_config['attn_drop_rate'],
        drop_path_rate=backend_config['drop_path_rate']
    )

    # --- 组合模型并移动到设备 ---
    model = ScatteringModel(frontend, backend)
    model = model.to(device)
    return model

# --- 模型创建逻辑定义 ---
def _create_vit(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """
    创建 none_vit 模型结构 (无前端 Scattering 网络，直接使用原始输入送入 ViT 后端)
    """
    from models.top_models import sn_ViT 
    model_config = config['model']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])
    model = sn_ViT(
        in_channels=config['training']["in_channels"],
        num_heads=backend_config['num_heads'],
        num_layers=backend_config['num_layers'],
        unit_embed_dim=backend_config['unit_embed_dim'],
        num_classes=config['training']['num_classes'],
        img_size=img_shape[0],
        patch_size=backend_config['patch_size'],
        drop_rate=backend_config['drop_rate'],
        attn_drop_rate=backend_config['attn_drop_rate'],
        drop_path_rate=backend_config['drop_path_rate']
    )
    model = model.to(device)
    return model

# --- 模型创建逻辑定义 ---
def _create_resnet50(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import CustomResNet 
    model_config = config['model']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])
    model = CustomResNet(
        model_name='resnet50',
        pretrained=backend_config['pretrained'],
        in_channels=config['training']["in_channels"],
        num_classes=config['training']['num_classes'],
        input_size=img_shape,
    )
    model = model.to(device)
    return model

# --- 模型创建逻辑定义 ---
def _create_sn_resnet50(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import CustomResNet 
    from models.base_models import sn_ScatteringBase

    model_config = config['model']
    frontend_config = model_config['frontend']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])

    # --- 创建前端模型 ---
    frontend = sn_ScatteringBase(
        J=frontend_config['J'],
        L=frontend_config['L'],
        N=img_shape[1],
        M=img_shape[0],
        second_order=frontend_config['second_order'],
        initialization=frontend_config['initialization'],
        seed=config['training']['seed'],
        learnable=frontend_config['learnable'],
        lr_orientation=frontend_config['lr_orientation'],
        lr_scattering=frontend_config['lr_scattering'],
        monitor_filters=frontend_config['monitor_filters'],
        filter_video=frontend_config['filter_video'],
        parameterization=frontend_config['parameterization']
    )

    # --- 计算后端输入尺寸 ---
    def compute_padding(M, N, J, L, second_order: bool, in_channel):
        M_padded = M // 2**J
        N_padded = N // 2**J
        if second_order:
            channel = (L * L * J * (J - 1) // 2) * in_channel
        else:
            channel = (L * L * J * (J - 1) // 2 + 1 + L * J) * in_channel
        return M_padded, N_padded, channel

    backend_img_shape_M, backend_img_shape_N, backend_inchannel = compute_padding(M=img_shape[1], 
                                                                                  N=img_shape[0], 
                                                                                  J=frontend_config['J'], 
                                                                                  L = frontend_config['L'], 
                                                                                  second_order = frontend_config['second_order'], 
                                                                                  in_channel = config['training']['in_channels']
                                                                                  )
    # --- 创建后端模型 ---
    backend = CustomResNet(
        model_name="resnet50",
        pretrained=backend_config['pretrained'],
        in_channels=backend_inchannel,
        num_classes=config['training']['num_classes'],
        input_size=(backend_img_shape_M, backend_img_shape_N)
    )

    # --- 组合模型并移动到设备 ---
    model = ScatteringModel(frontend, backend)
    model = model.to(device)
    return model

# --- 模型容器定义 ---
class MulScattering_Sx_Module(nn.Module):
    """组合前端散射变换和后端Resnet的完整模型"""
    def __init__(self, frontend, backend, choice = "S0"):
        super().__init__()
        self.frontend = frontend
        self.backend = backend
        self.choice = choice
    def forward(self, x):
        # 前端处理：获取散射系数
        S = self.frontend(x)
        # S可能是元组或列表，取决于前端实现
        if isinstance(S, (tuple, list)):
            S0, S1, S2 = S[0], S[1], S[2]
        else:
            # 假设S是字典或其他格式
            S0, S1, S2 = S['S0'], S['S1'], S['S2']

        # 后端处理：分类
        if self.choice == "S0":
            return self.backend(S0)
        elif self.choice == "S1":
            return self.backend(S1)
        else:
            return self.backend(S2)

# --- 模型创建逻辑定义 ---
def _create_mulsn_sx_resnet50(config: Dict[str, Any], device: torch.device) -> nn.Module:

    from models.top_models import CustomResNet 
    from models.base_models import sn_MultiScatteringBase
    model_config = config['model']
    frontend_config = model_config['frontend']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])

    # --- 创建前端模型 ---
    frontend = sn_MultiScatteringBase(
        J=frontend_config['J'],
        L=frontend_config['L'],
        N=img_shape[1],
        M=img_shape[0],
        second_order=frontend_config['second_order'],
        initialization=frontend_config['initialization'],
        seed=config['training']['seed'],
        learnable=frontend_config['learnable'],
        lr_orientation=frontend_config['lr_orientation'],
        lr_scattering=frontend_config['lr_scattering'],
        monitor_filters=frontend_config['monitor_filters'],
        filter_video=frontend_config['filter_video'],
        parameterization=frontend_config['parameterization']
    )

    # --- 计算后端输入尺寸 ---
    def compute_padding(M, N, J, L, choice = "S0"):
        M_padded = ((M + 2 ** J) // 2 ** J + 1) * 2 ** J
        N_padded = ((N + 2 ** J) // 2 ** J + 1) * 2 ** J
        channels = 0
        if choice == "S0":
            channels = 1 + J * L
        elif choice == "S1":
            channels = 1 + (J - 1) * L + J * L + (J - 1) * J * L * L // 2
            M_padded = M_padded // 2
            N_padded = N_padded // 2
        else:
            channels = 1 + 2 * (J - 1) * L + (J - 1) * J * L * L // 2 - (J - 1) * L * L
            M_padded = M_padded // 2**2
            N_padded = N_padded // 2**2
        return M_padded, N_padded, channels

    M, N = img_shape[0], img_shape[1] # 假设 img_shape 是 [H, W]
    backend_img_shape_M, backend_img_shape_N, backend_channels = compute_padding(M=M, N=N, J=frontend_config['J'], L = frontend_config['L'], choice = frontend_config['Sx'])

    # --- 创建后端模型 ---
    backend = CustomResNet(
        model_name="resnet50",
        pretrained=backend_config['pretrained'],
        in_channels=backend_channels,
        num_classes=config['training']['num_classes'],
        input_size=(backend_img_shape_M, backend_img_shape_N)
    )

    # --- 组合模型并移动到设备 ---
    model = MulScattering_Sx_Module(frontend, backend, choice = frontend_config['Sx'])
    model = model.to(device)
    return model

# --- 模型创建逻辑定义 ---
def _create_mulsn_sx_vit(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import sn_ViT 
    from models.base_models import sn_MultiScatteringBase

    model_config = config['model']
    frontend_config = model_config['frontend']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])

    # --- 创建前端模型 ---
    frontend = sn_MultiScatteringBase(
        J=frontend_config['J'],
        L=frontend_config['L'],
        N=img_shape[1],
        M=img_shape[0],
        second_order=frontend_config['second_order'],
        initialization=frontend_config['initialization'],
        seed=config['training']['seed'],
        learnable=frontend_config['learnable'],
        lr_orientation=frontend_config['lr_orientation'],
        lr_scattering=frontend_config['lr_scattering'],
        monitor_filters=frontend_config['monitor_filters'],
        filter_video=frontend_config['filter_video'],
        parameterization=frontend_config['parameterization']
    )

   # --- 计算后端输入尺寸 ---
    def compute_padding(M, N, J, L, choice = "S0"):
        M_padded = ((M + 2 ** J) // 2 ** J + 1) * 2 ** J
        N_padded = ((N + 2 ** J) // 2 ** J + 1) * 2 ** J
        channels = 0
        if choice == "S0":
            channels = 1 + J * L
        elif choice == "S1":
            channels = 1 + (J - 1) * L + J * L + (J - 1) * J * L * L // 2
            M_padded = M_padded // 2
            N_padded = N_padded // 2
        else:
            channels = 1 + 2 * (J - 1) * L + (J - 1) * J * L * L // 2 - (J - 1) * L * L
            M_padded = M_padded // 2**2
            N_padded = N_padded // 2**2
        return M_padded, N_padded, channels

    M, N = img_shape[0], img_shape[1] # 假设 img_shape 是 [H, W]
    backend_img_shape_M, backend_img_shape_N, backend_channels = compute_padding(M=M, N=N, J=frontend_config['J'], L = frontend_config['L'], choice = frontend_config['Sx'])
    
    # --- 创建后端模型 ---
    backend = sn_ViT(
        in_channels=backend_channels,
        num_heads=backend_config['num_heads'],
        num_layers=backend_config['num_layers'],
        unit_embed_dim=backend_config['unit_embed_dim'],
        num_classes=config['training']['num_classes'],
        img_size=backend_img_shape_M,
        patch_size=backend_config['patch_size'],
        drop_rate=backend_config['drop_rate'],
        attn_drop_rate=backend_config['attn_drop_rate'],
        drop_path_rate=backend_config['drop_path_rate']
    )

    # --- 组合模型并移动到设备 ---
    model = MulScattering_Sx_Module(frontend, backend, choice = frontend_config['Sx'])
    model = model.to(device)
    return model

# --- 模型创建逻辑定义 ---
def _create_DeiT(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import CustomDeiT 
    model_config = config['model']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])
    model = CustomDeiT(
        model_name=backend_config['sub_type'],
        pretrained=backend_config['pretrained'],
        in_channels=config['training']["in_channels"],
        num_classes=config['training']['num_classes'],
        input_size=img_shape,
    )
    model = model.to(device)
    return model

def _create_PVT(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import CustomPVT 
    model_config = config['model']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])
    model = CustomPVT(
        model_name=backend_config['sub_type'],
        pretrained=backend_config['pretrained'],
        in_channels=config['training']["in_channels"],
        num_classes=config['training']['num_classes'],
        input_size=img_shape,
    )
    model = model.to(device)
    return model

def _create_Swin(config: Dict[str, Any], device: torch.device) -> nn.Module:
    from models.top_models import CustomSwin 
    model_config = config['model']
    backend_config = model_config['backend']
    img_shape = tuple(config["training"]['img_shape'])
    model = CustomSwin(
        model_name=backend_config['sub_type'],
        pretrained=backend_config['pretrained'],
        in_channels=config['training']["in_channels"],
        num_classes=config['training']['num_classes'],
        input_size=img_shape,
    )
    model = model.to(device)
    return model

# --- 模型注册表 ---
# 这里定义了模型类型字符串与创建函数的映射关系
_MODEL_CREATION_REGISTRY = {
    "mulsn_vit": _create_mulsn_vit,
    "sn_vit" : _create_sn_vit,
    "vit" : _create_vit,
    "resnet50": _create_resnet50,
    "sn_resnet50": _create_sn_resnet50,
    "mulsn_sx_resnet50": _create_mulsn_sx_resnet50,
    "mulsn_sx_vit": _create_mulsn_sx_vit,
    "DeiT": _create_DeiT,
    "PVT": _create_PVT,
    "Swin": _create_Swin,
}

def create_model_from_config(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """
    根据配置文件中的 model.type 字段动态创建模型。

    Args:
        config: 包含模型配置的字典。
        device: 模型应加载到的设备 (e.g., 'cuda', 'cpu').

    Returns:
        创建并加载到指定设备的 PyTorch 模型实例。
    """
    model_type = config['model']['type']

    if model_type not in _MODEL_CREATION_REGISTRY:
        raise ValueError(f"Model type '{model_type}' is not supported. "
                         f"Available types: {list(_MODEL_CREATION_REGISTRY.keys())}")

    # 获取对应的创建函数
    creation_func = _MODEL_CREATION_REGISTRY[model_type]

    # 调用函数创建模型
    model = creation_func(config, device)

    print(f"Creating model: {model_type}")
    
    return model

