from torchvision import models
import torch.nn as nn
import torch
from timm.models.layers import PatchEmbed, Mlp, DropPath #, trunc_normal_, lecun_normal_
import timm
from functools import partial
from typing import Tuple, Callable, Optional, List

def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                    bias=False)


class BasicBlock(nn.Module):
    """
    Standard wideresnet basicblock
    """
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class AttentionMul(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # self.qkv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape # 300,14*14,576
        # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

class AttentionBlock(nn.Module):

    def __init__(
            self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., init_values=None,
            drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x
class AttentionBlockMul(nn.Module):

    def __init__(
            self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0., init_values=None,
            drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim) #dim=64*3
        # self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.attn = AttentionMul(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

class sn_ViT(nn.Module):
    """
    专为散射网络(scattering)输入设计的视觉Transformer(ViT)模型
    采用ViT-tiny架构，适用于处理散射变换后的特征
    
    该模型特点：
    1. 包含批归一化层处理散射特征
    2. 使用位置编码增强空间信息
    3. 采用多头自注意力机制提取特征
    4. 使用全局池化进行特征聚合
    """
    
    def __init__(self, 
             in_channels: int = 3,               # 输入通道数，对应散射变换后的特征通道数量
             num_heads: int = 3,                 # 多头注意力机制的头数
             num_layers: int = 3,                # Transformer编码器层数
             unit_embed_dim: int = 128,          # 每个注意力头的基础嵌入维度
             num_classes: int = 10,              # 分类任务的类别数量
             img_size: int = 8,                  # 输入图像尺寸（假设为正方形）
             patch_size: int = 1,                # 图像分割的块大小，决定token数量
             drop_rate: float = 0.0,             # Head和MLP的Dropout率
             attn_drop_rate: float = 0.0,        # Attention矩阵的Dropout率
             drop_path_rate: float = 0.1):       # Stochastic Depth概率
        """
        初始化散射专用ViT模型
        """
        super(sn_ViT, self).__init__()
        
        # 定义层归一化和激活函数
        norm_layer = partial(nn.LayerNorm, eps=1e-6)  # 设置LayerNorm的epsilon值
        act_layer = nn.GELU  # 使用GELU作为激活函数
        
        # 保存关键超参数
        self.unit_embed_dim = unit_embed_dim  # 基础嵌入维度
        self.embed_dim = unit_embed_dim * num_heads  # 总嵌入维度 = 基础维度 × 注意力头数
        self.num_classes = num_classes  # 分类类别数
        self.in_channels = in_channels  # 输入通道数
        self.img_size = img_size  # 输入图像尺寸
        self.patch_size = patch_size  # patch大小
        self.standard = False  # 标志位，用于区分是标准ViT还是适配散射的ViT
        
        # 批归一化层，用于处理散射特征
        self.bn0 = nn.BatchNorm2d(self.in_channels, eps=1e-5, affine=True)
        
        # Patch嵌入层，将2D图像转换为1D token序列
        self.patch_embed = PatchEmbed(
            img_size=self.img_size, 
            patch_size=self.patch_size, 
            in_chans=self.in_channels, 
            embed_dim=self.embed_dim)
        
        # 计算patch数量
        num_patches = self.patch_embed.num_patches
        
        # 位置编码长度，等于patch数量
        embed_len = num_patches
        
        # 位置编码：为每个patch添加位置信息
        self.pos_embed = nn.Parameter(torch.randn(1, embed_len, self.embed_dim) * .02)
        # 位置dropout
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # 随机深度衰减规则，用于在不同层应用不同的dropout率
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]
        
        # Transformer编码器块序列
        self.blocks_whole = nn.Sequential(*[
            AttentionBlock(
                dim=self.embed_dim,  # 嵌入维度
                num_heads=num_heads,  # 注意力头数
                mlp_ratio=4.,  # MLP隐藏层维度与嵌入维度的比例
                qkv_bias=True,  # 是否在QKV计算中使用偏置
                init_values=None,  # 层缩放初始化值
                drop=drop_rate,  # MLP dropout率
                attn_drop=attn_drop_rate,  # 注意力dropout率
                drop_path=dpr[i],  # 随机深度dropout率
                norm_layer=norm_layer,  # 归一化层类型
                act_layer=act_layer)  # 激活函数类型
            for i in range(num_layers)])  # 创建num_layers个相同的块
        
        # Transformer输出的归一化层
        self.norm = norm_layer(self.embed_dim)
        
        # 分类头前的归一化层
        self.fc_norm = nn.Identity()
        
        # 分类头，将特征映射到类别logits
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def global_pool(self, x):
        x = x.mean(dim=1)
        return x

    def forward(self, x):
        """
        前向传播函数，定义数据处理流程
        
        参数:
            x: 输入张量，形状为[batch_size, in_channels, img_size, img_size]
               通常为散射变换后的特征
        
        返回:
            分类logits，形状为[batch_size, num_classes]
        
        处理流程:
            1. 通过批归一化层处理输入
            2. 将2D特征转换为1D token序列
            3. 添加位置编码
            4. 通过Transformer编码器提取特征
            5. 归一化特征
            6. 全局池化聚合特征
            7. 通过分类头输出logits
        """
        # 将输入通过批归一化层，处理散射特征
        x = self.bn0(x)
        
        # 将2D图像分割成patches并嵌入到向量空间
        x = self.patch_embed(x)
        
        # 添加位置编码，增强空间位置信息
        x = x + self.pos_embed
        
        # 应用位置dropout（当前设置为0，不起作用）
        x = self.pos_drop(x)
        
        # 通过Transformer编码器块序列提取特征
        x = self.blocks_whole(x)
        
        # 对Transformer输出进行层归一化
        x = self.norm(x)
        
        # 全局池化，聚合所有token的特征
        x = self.global_pool(x)
        
        # 应用分类头前的归一化（当前为Identity，不起作用）
        x = self.fc_norm(x)
        
        # 通过分类头得到最终的类别logits
        x = self.head(x)
        
        return x

class sn_MulViT(nn.Module):
    """
    专为散射变换（Scattering Transform）多阶输出设计的 Vision Transformer。
    支持多分辨率输入，通过传入最大的 patch_size 自动对齐 token 数量。
    """

    def __init__(
        self,
        img_shape: Tuple[int, int],       # 原始输入图像尺寸 (H, W)
        L: int,                           # 方向数
        J: int,                           # 尺度数
        max_patch_size: int = 4,          # S0 分支使用的最大 Patch Size
        num_heads: int = 3,               # 注意力头数 (注意：此处逻辑似乎隐含了 num_heads 对应分支数或拼接后的倍数)
        num_layers: int = 6,              # Transformer 层数
        unit_embed_dim: int = 128,        # 单个分支的基础嵌入维度
        num_classes: int = 10,            # 分类类别数
        in_channels: int = 3,             # 原始图像通道数
        drop_rate: float = 0.0,           # Head 和 MLP 的 Dropout
        attn_drop_rate: float = 0.0,      # Attention 矩阵的 Dropout
        drop_path_rate: float = 0.1,      # Stochastic Depth 概率
    ):
        super(sn_MulViT, self).__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        act_layer = nn.GELU
        # === 基础配置 ===
        self.unit_embed_dim = unit_embed_dim
        # 拼接后的总嵌入维度。注意：如果 num_heads 不等于 3，这里可能需要根据实际拼接逻辑调整
        self.embed_dim = unit_embed_dim * num_heads 
        self.num_classes = num_classes

        # === 1. 计算各阶散射输出的通道数 ===
        # 根据散射变换原理计算理论通道数
        n_order0 = 1 + J * L
        n_order1 = 1 + (J - 1) * L + J * L + (J - 1) * J * L * L // 2
        n_order2 = 1 + 2 * (J - 1) * L + (J - 1) * J * L * L // 2 - (J - 1) * L * L

        self.in_channels_0 = in_channels * n_order0
        self.in_channels_1 = in_channels * n_order1
        self.in_channels_2 = in_channels * n_order2

        # === 2. 计算各阶的空间分辨率 ===
        H, W = img_shape
        scale0 = max(0, J - 3)
        scale1 = max(0, J - 2)
        scale2 = J - 1

        self.img_size_0 = (H // (2 ** scale0), W // (2 ** scale0))
        self.img_size_1 = (H // (2 ** scale1), W // (2 ** scale1))
        self.img_size_2 = (H // (2 ** scale2), W // (2 ** scale2))

        # === 3. 基于 Max Patch Size 自动计算其余分支 ===
        # 逻辑：S0 分辨率是 S1 的 2 倍，是 S2 的 4 倍。
        # 为保证 Token 数量 (H/P) 一致，Patch Size 需保持相同倍数关系。
        if max_patch_size % 4 != 0:
            raise ValueError(f"max_patch_size ({max_patch_size}) 必须能被 4 整除，"
                             f"否则 S2 分支的 patch_size 将不是整数。")

        self.patch_size_0 = max_patch_size
        self.patch_size_1 = max_patch_size // 2
        self.patch_size_2 = max_patch_size // 4

        # 验证 Token 数量一致性
        h0, w0 = self.img_size_0[0] // self.patch_size_0, self.img_size_0[1] // self.patch_size_0
        h1, w1 = self.img_size_1[0] // self.patch_size_1, self.img_size_1[1] // self.patch_size_1
        h2, w2 = self.img_size_2[0] // self.patch_size_2, self.img_size_2[1] // self.patch_size_2
        
        num_patches_0 = h0 * w0
        num_patches_1 = h1 * w1
        num_patches_2 = h2 * w2

        assert num_patches_0 == num_patches_1 == num_patches_2, \
            f"Token 数量计算不一致! S0:{num_patches_0}, S1:{num_patches_1}, S2:{num_patches_2}。\n" \
            f"请检查 img_shape {img_shape} 是否能被 2^J 和 patch_size 整除。"

        num_patches = num_patches_0

        # === 4. 构建网络模块 ===
        
        # BatchNorm (针对散射系数的高方差特性)
        self.bn0 = nn.BatchNorm2d(self.in_channels_0, eps=1e-5, affine=True)
        self.bn1 = nn.BatchNorm2d(self.in_channels_1, eps=1e-5, affine=True)
        self.bn2 = nn.BatchNorm2d(self.in_channels_2, eps=1e-5, affine=True)

        # Patch Embeddings
        self.patch_embed_0 = PatchEmbed(
            img_size=self.img_size_0, patch_size=self.patch_size_0, 
            in_chans=self.in_channels_0, embed_dim=self.unit_embed_dim
        )
        self.patch_embed_1 = PatchEmbed(
            img_size=self.img_size_1, patch_size=self.patch_size_1, 
            in_chans=self.in_channels_1, embed_dim=self.unit_embed_dim
        )
        self.patch_embed_2 = PatchEmbed(
            img_size=self.img_size_2, patch_size=self.patch_size_2, 
            in_chans=self.in_channels_2, embed_dim=self.unit_embed_dim
        )

        # Positional Embedding (Shared & Dropout)
        # 注意：这里是在拼接前应用，维度为 unit_embed_dim
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, self.unit_embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Transformer Encoder Blocks
        # 随机深度衰减规则
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]

        self.blocks_whole = nn.Sequential(*[
            AttentionBlockMul(
                dim=self.embed_dim, 
                num_heads=num_heads, 
                mlp_ratio=4., 
                qkv_bias=True, 
                init_values=None,
                drop=drop_rate,           # MLP Dropout
                attn_drop=attn_drop_rate, # Attention Matrix Dropout
                drop_path=dpr[i],         # Stochastic Depth
                norm_layer=norm_layer,
                act_layer=act_layer
            )
            for i in range(num_layers)
        ])

        # Normalization & Head
        self.norm = norm_layer(self.embed_dim)
        self.fc_norm = nn.Identity()
        self.head = nn.Linear(self.embed_dim, num_classes)

    def global_pool(self, x):
        """
        Global Average Pooling.
        修正说明：没有cls Token，所以对所有 Token (dim=1) 取平均。
        """
        return x.mean(dim=1)

    def forward(self, x0, x1, x2):
        # 1. Pre-processing (BN)
        x0 = self.bn0(x0)
        x1 = self.bn1(x1)
        x2 = self.bn2(x2)

        # 2. Patch Embedding
        x0 = self.patch_embed_0(x0)
        x1 = self.patch_embed_1(x1)
        x2 = self.patch_embed_2(x2)

        # 3. Positional Embedding (Shared) & Dropout
        x0 = self.pos_drop(x0 + self.pos_embed)
        x1 = self.pos_drop(x1 + self.pos_embed)
        x2 = self.pos_drop(x2 + self.pos_embed)

        # 4. Concatenation
        # (B, N, D) * 3 -> (B, N, 3*D)
        x = torch.cat((x0, x1, x2), dim=2)

        # 5. Transformer Blocks
        x = self.blocks_whole(x)

        # 6. Output Head
        x = self.norm(x)
        x = self.global_pool(x)
        x = self.fc_norm(x)
        x = self.head(x)
        
        return x

class CustomResNet(nn.Module):
    def __init__(self, model_name: str = 'resnet18', pretrained: bool = False,
                 in_channels: int = 3, num_classes: int = 1000, input_size: tuple = (224, 224)):
        """
        初始化自定义的 ResNet 模型。

        Args:
            model_name (str): 模型名称，如 'resnet18', 'resnet34', 'resnet50' 等。
            pretrained (bool): 是否加载 ImageNet 预训练权重。
            in_channels (int): 输入图像通道数（如1表示灰度图，3表示RGB）。
            num_classes (int): 分类类别数。
            input_size (tuple): 输入图像尺寸 (H, W)，用于检查是否满足最小尺寸要求。
        """
        super(CustomResNet, self).__init__()
        
        # 支持的模型列表
        supported_models = {
            'resnet18': models.resnet18,
            'resnet34': models.resnet34,
            'resnet50': models.resnet50,
            'resnet101': models.resnet101,
            'resnet152': models.resnet152,
        }
        
        if model_name not in supported_models:
            raise ValueError(f"Unsupported model: {model_name}. Choose from {list(supported_models.keys())}")
        
        weights = "IMAGENET1K_V1" if pretrained else None
        base_model = supported_models[model_name](weights=weights)
        
        # 修改第一层卷积以支持任意输入通道
        if in_channels != 3:
            old_conv1 = base_model.conv1
            base_model.conv1 = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_conv1.out_channels,
                kernel_size=old_conv1.kernel_size,
                stride=old_conv1.stride,
                padding=old_conv1.padding,
                bias=old_conv1.bias is not None
            )
            if pretrained:
                with torch.no_grad():
                    if in_channels < 3:
                        base_model.conv1.weight[:, :in_channels, :, :] = old_conv1.weight[:, :in_channels, :, :].clone()
                    else:
                        base_model.conv1.weight[:, :3, :, :] = old_conv1.weight.clone()
                        nn.init.kaiming_normal_(base_model.conv1.weight[:, 3:, :, :], mode='fan_out', nonlinearity='relu')
        
        # 修改分类器（全连接层）
        fc_features = base_model.fc.in_features
        base_model.fc = nn.Linear(fc_features, num_classes)
        
        # 保存修改后的模型
        self.model = base_model
        
        # 可选：验证输入尺寸是否合理
        min_size = 32
        if input_size[0] < min_size or input_size[1] < min_size:
            print(f"Warning: Input size {input_size} is smaller than recommended minimum ({min_size}x{min_size}).")
    
    def forward(self, x):
        return self.model(x)


class CustomDeiT(nn.Module):
    def __init__(self, model_name: str = 'deit_small_patch16_224', pretrained: bool = False,
                 in_channels: int = 3, num_classes: int = 1000, input_size: tuple = (224, 224)):
        """
        Args:
            input_size (tuple): 指定输入图像尺寸，例如 (512, 512)。
                                如果该尺寸与 model_name 默认尺寸(224)不同，
                                timm 会自动对位置编码进行插值以适配新尺寸。
        """
        super(CustomDeiT, self).__init__()
        
        supported_models = ['deit3_base_patch16_224', 'deit3_base_patch16_384', 'deit3_huge_patch14_224', 'deit3_large_patch16_224', 
                            'deit3_large_patch16_384', 'deit3_medium_patch16_224', 'deit3_small_patch16_224', 'deit3_small_patch16_384', 
                            'deit_base_distilled_patch16_224', 'deit_base_distilled_patch16_384', 'deit_base_patch16_224', 'deit_base_patch16_384',
                              'deit_small_distilled_patch16_224', 'deit_small_patch16_224', 'deit_tiny_distilled_patch16_224', 'deit_tiny_patch16_224']
        
        if model_name not in supported_models:
            # 尝试模糊匹配，防止用户输错
            raise ValueError(f"Unsupported model: {model_name}. Try: {supported_models}")

        print(f"Initializing {model_name} with in_channels={in_channels}...")

        # 1. 显式传入 img_size
        # 这是解决尺寸不匹配的关键参数
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=num_classes,
            img_size=input_size  # <--- 在这里传入新的尺寸 (512, 512)
        )
        
    def forward(self, x):
        return self.model(x)
    

class CustomPVT(nn.Module):
    def __init__(self, model_name: str = 'pvt_v2_b0', pretrained: bool = False,
                 in_channels: int = 3, num_classes: int = 1000, input_size: tuple = (224, 224)):
        """
        初始化自定义的 PVT (Pyramid Vision Transformer) 模型。
        
        PVT 特点：
        不同于标准 ViT (Columnar结构)，PVT 采用了 Pyramid (金字塔) 结构。
        它包含 4 个 Stage，分辨率分别为 1/4, 1/8, 1/16, 1/32，使其可以像 ResNet 一样无缝替换到检测/分割任务中。

        Args:
            model_name (str): 模型名称，支持 'pvt_tiny' (v1) 或 'pvt_v2_b0' (v2 改进版)。
            pretrained (bool): 是否加载 ImageNet 预训练权重。
            in_channels (int): 输入图像通道数。
            num_classes (int): 分类类别数。
            input_size (tuple): 输入图像尺寸。PVT 对尺寸适应性较好，但建议为 32 的倍数。
        """
        super(CustomPVT, self).__init__()
        
        # 支持的模型列表 (基于 timm 命名规范)
        # pvt_tiny: 原始 PVT-Tiny (参数量约 13M)
        # pvt_v2_b0: PVT v2 版的 Tiny (参数量约 3M，效率更高)
        # pvt_v2_b1: PVT v2 版的 Small (参数量约 14M)
        supported_models = ['pvt_v2_b0', 'pvt_v2_b1', 'pvt_v2_b2', 'pvt_v2_b2_li', 'pvt_v2_b3', 
                            'pvt_v2_b4', 'pvt_v2_b5', 'twins_pcpvt_base', 
                            'twins_pcpvt_large', 'twins_pcpvt_small']
        
        if model_name not in supported_models:
            # 尝试模糊匹配，防止用户输错
            raise ValueError(f"Unsupported model: {model_name}. Try: {supported_models}")

        print(f"Initializing {model_name} with in_channels={in_channels}...")

        # -----------------------------------------------------------
        # 1. 模型构建与通道适配
        # -----------------------------------------------------------
        # timm 的 create_model 非常强大，它会自动处理以下逻辑：
        # 1. 加载对应架构。
        # 2. 如果 in_channels != 3：
        #    - 它会自动修改第一层 Patch Embedding 的卷积层输入通道。
        #    - 如果 pretrained=True，它会自动通过求和(sum)或复制(repeat)策略重用预训练权重。
        # 3. 如果 num_classes != 1000：
        #    - 它会自动重置分类头 (Head)。
        # -----------------------------------------------------------
        try:
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                in_chans=in_channels,
                num_classes=num_classes,
                # img_size=input_size  # <--- 在这里传入新的尺寸 (512, 512)
                # scriptable=False # PVT 包含一些复杂的 Attention 操作，有时需要关闭 scriptable
            )
        except Exception as e:
            raise RuntimeError(f"Failed to create model via timm: {e}. Please ensure `pip install timm` is up to date.")
        # -----------------------------------------------------------
        # 2. 尺寸验证
        # -----------------------------------------------------------
        # PVT 是分阶段下采样的 (stride 4 -> 8 -> 16 -> 32)
        # 所以输入尺寸最好是 32 的倍数，否则在最后阶段可能会出现尺寸不匹配
        if input_size[0] % 32 != 0 or input_size[1] % 32 != 0:
            print(f"Warning: Input size {input_size} is not a multiple of 32.")
            print("PVT uses a pyramid structure (downsample rate=32). Odd shapes might cause padding issues.")

    def forward(self, x):
        return self.model(x)

class CustomSwin(nn.Module):
    def __init__(self, model_name: str = 'swin_tiny_patch4_window7_224', pretrained: bool = False,
                 in_channels: int = 3, num_classes: int = 1000, input_size: tuple = (224, 224)):
        """
        初始化自定义的 Swin Transformer 模型。

        Swin Transformer 特点：
        1. 层次化 (Hierarchical)：像 ResNet 一样产生不同分辨率的特征图 (4x, 8x, 16x, 32x)。
        2. 移动窗口 (Shifted Windows)：在非重叠的局部窗口内计算注意力，并通过移动窗口机制实现跨窗口信息交互。
        3. 线性复杂度：计算量与图像尺寸成线性关系，而非标准 ViT 的平方关系。

        Args:
            model_name (str): 模型名称。Swin 的命名包含 Patch大小、Window大小和输入尺寸。
                              例如: 'swin_tiny_patch4_window7_224'。
            pretrained (bool): 是否加载 ImageNet 预训练权重。
            in_channels (int): 输入图像通道数。
            num_classes (int): 分类类别数。
            input_size (tuple): 输入图像尺寸。Swin 对尺寸有窗口对齐要求，通常建议为 32 的倍数。
        """
        super(CustomSwin, self).__init__()
        
        # 支持的模型列表 (基于 timm 命名规范)
        # 命名格式: swin_[规模]_patch[块大小]_window[窗口大小]_[预训练分辨率]
        # Swin-T (Tiny): C=96, layer numbers={2, 2, 6, 2}
        supported_models = [
            # V1 版本
            'swin_base_patch4_window7_224',   # Swin-B (窗口大小7, 输入224x224)
            'swin_base_patch4_window12_384',  # Swin-B (窗口大小12, 输入384x384)
            'swin_large_patch4_window7_224',  # Swin-L (窗口大小7, 输入224x224)
            'swin_large_patch4_window12_384', # Swin-L (窗口大小12, 输入384x384)
            'swin_small_patch4_window7_224',  # Swin-S (窗口大小7, 输入224x224)
            'swin_tiny_patch4_window7_224',   # Swin-T (窗口大小7, 输入224x224)
            
            # Swin V2 版本 (针对高分辨率和训练稳定性优化)
            'swinv2_tiny_window8_256',     # SwinV2-T (窗口大小8, 输入256x256)
            'swinv2_tiny_window16_256',    # SwinV2-T (窗口大小16, 输入256x256)
            'swinv2_small_window8_256',    # SwinV2-S (窗口大小8, 输入256x256)
            'swinv2_small_window16_256',   # SwinV2-S (窗口大小16, 输入256x256)
            'swinv2_base_window8_256',     # SwinV2-B (窗口大小8, 输入256x256)
            'swinv2_base_window12_192',    # SwinV2-B (窗口大小12, 输入192x192)
            'swinv2_base_window16_256',    # SwinV2-B (窗口大小16, 输入256x256)
            'swinv2_large_window12_192',   # SwinV2-L (窗口大小12, 输入192x192)
        ]
        
        # 简单的模糊检查
        if not any(name in model_name for name in ['swin', 'swinv2']):
             print(f"Warning: {model_name} might not be a valid Swin model name. Supported prefixes: swin, swinv2")

        print(f"Initializing {model_name} with in_channels={in_channels}...")

        # -----------------------------------------------------------
        # 1. 模型构建与通道适配
        # -----------------------------------------------------------
        # Swin Transformer 的第一层是 Patch Partition (类似于卷积)。
        # 当 in_channels != 3 时，timm 会自动替换 PatchEmbed 中的 proj 层。
        # -----------------------------------------------------------
        try:
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                in_chans=in_channels,
                num_classes=num_classes,
                img_size=input_size  # <--- 在这里传入新的尺寸 (512, 512)
            )
        except Exception as e:
             raise RuntimeError(f"Failed to create Swin model: {e}. Ensure model_name is correct (e.g., 'swin_tiny_patch4_window7_224').")
        # -----------------------------------------------------------
        # 2. 尺寸验证
        # -----------------------------------------------------------
        # Swin 的 Window Attention 机制依赖于窗口大小 (通常 window_size=7)。
        # 如果特征图尺寸不能被窗口大小整除，代码通常会进行 Padding，但这会影响效率或逻辑。
        # 加上 32 倍下采样 (4 -> 8 -> 16 -> 32)，输入尺寸最好是 32 * window_size 的倍数
        # 但通常只要是 32 的倍数 (224, 256, 384) 即可满足 window=7 的对齐要求。
        if input_size[0] % 32 != 0 or input_size[1] % 32 != 0:
            print(f"Warning: Input size {input_size} is not a multiple of 32.")
            print("Swin Transformer relies on window-based attention. Irregular sizes may trigger dynamic padding or shape mismatches.")

    def forward(self, x):
        return self.model(x)