import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import glob
from typing import Tuple, List, Dict, Optional

class SpectrogramDataset(Dataset):
    """适配 (543, 512) float16 单通道频谱图的数据集类"""
    
    def __init__(self, 
                 root_dir: str, 
                 transform: Optional[transforms.Compose] = None,
                 target_size: Tuple[int, int] = (512, 512)):
        self.root_dir = root_dir
        self.transform = transform
        self.target_size = target_size
        
        self.classes = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        self.classes.sort()
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            npy_files = glob.glob(os.path.join(class_dir, "*.npy"))
            for file_path in npy_files:
                self.samples.append((file_path, self.class_to_idx[class_name]))
        
        print(f"✅ 成功加载: {len(self.samples)} 个样本，共 {len(self.classes)} 个类别")

    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        file_path, label = self.samples[idx]
        
        try:
            # 1. 加载数据 (float16)
            # 注意：不再使用 .item()，直接读取数组
            data = np.load(file_path, allow_pickle=True).astype(np.float32) 
            # data = np.load(file_path, allow_pickle=True).item()['data'].astype(np.float32) 
            # 2. 转换为 Tensor 并增加通道维度 (H, W) -> (C, H, W)
            # 结果形状变为 (1, 543, 512)
            spectrogram = torch.from_numpy(data).unsqueeze(0)
            
            # 3. 尺寸处理: 543 -> 512 (如果需要统一尺寸)
            # 这里采用中心裁剪，或者你可以直接 resize
            if spectrogram.shape[1] != self.target_size[0] or spectrogram.shape[2] != self.target_size[1]:
                # 简单处理：截取前 512 行
                spectrogram = spectrogram[:, :self.target_size[0], :self.target_size[1]]
            
            # 4. 应用转换 (如标准化)
            if self.transform:
                spectrogram = self.transform(spectrogram)
            
            return spectrogram, label
            
        except Exception as e:
            print(f"❌ 加载错误 {file_path}: {e}")
            dummy = torch.zeros((1, self.target_size[0], self.target_size[1]))
            return dummy, label

def get_transforms(mode: str = 'train', mean: float = 0.5, std: float = 0.5):
    """
    针对单通道数据的转换。
    注意：transforms.ToTensor() 适用于 HWC 图像，
    由于我们已经是 CHW 且是 float，这里主要做 Normalize。
    """
    return transforms.Compose([
        # 如果需要数据增强可以加在这里
        transforms.Normalize(mean=[mean], std=[std])
    ])

def load_data(
    data_dir: str,
    batch_size: int = 32,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    num_workers: int = 0, # Windows 下建议先设为 0 调试
    target_size: Tuple[int, int] = (512, 512),
    seed: int = 42
) -> Dict[str, DataLoader]:
    
    torch.manual_seed(seed)
    
    # 1. 先创建完整数据集（不带 transform）
    full_dataset = SpectrogramDataset(root_dir=data_dir, target_size=target_size)
    
    total_size = len(full_dataset)
    test_size = int(test_ratio * total_size)
    val_size = int(val_ratio * total_size)
    train_size = total_size - val_size - test_size
    
    # 2. 分割
    train_indices, val_indices, test_indices = random_split(
        range(total_size), [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    # 3. 定义子集包装类以应用不同的 transform
    class SubsetWithTransform(Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y
        def __len__(self):
            return len(self.subset)

    # 4. 创建加载器
    # 假设均值和标准差为 0.5 (建议通过计算得出)
    train_loader = DataLoader(
        SubsetWithTransform(torch.utils.data.Subset(full_dataset, train_indices), get_transforms('train')),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    
    val_loader = DataLoader(
        SubsetWithTransform(torch.utils.data.Subset(full_dataset, val_indices), get_transforms('val')),
        batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    test_loader = DataLoader(
        SubsetWithTransform(torch.utils.data.Subset(full_dataset, test_indices), get_transforms('test')),
        batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return {'train': train_loader, 'val': val_loader, 'test': test_loader}