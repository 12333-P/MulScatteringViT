import os
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F  # 新增引用
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
# 更新 AMP 导入方式以适配 PyTorch 2.x+
from torch.amp import autocast, GradScaler 
import argparse
import yaml
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from typing import Dict, Any, Tuple, Optional
import warnings
import platform  # 新增：用于检测操作系统

# 过滤 timm 的版本警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 导入自定义模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_load import load_data, SpectrogramDataset
from model_factory import create_model_from_config

# 工具函数
class AverageMeter:
    """计算并存储平均值和当前值"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

def accuracy(output, target, topk=(1,)):
    """计算指定k值的精度"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].contiguous().reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def set_seed(seed: int):
    """设置随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_checkpoint(state, filepath):
    """保存模型检查点"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(filepath))
    print(f"Checkpoint saved to {filepath}")

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """加载模型检查点"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Checkpoint loaded from {checkpoint_path}, epoch {checkpoint['epoch']}")
    return checkpoint

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    config: Dict[str, Any],
    scaler: Optional[GradScaler] = None,
    scheduler: Optional[Any] = None,
    logger: Optional[SummaryWriter] = None
) -> Dict[str, float]:
    """训练一个epoch (包含梯度累积)"""
    model.train()  # 将模型设为训练模式（启用 Dropout、BatchNorm 更新等）
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    end = time.time()
    
    # 获取累积步数，默认为1（不累积）
    accum_steps = config['training'].get('accumulation_steps', 1)
    
    optimizer.zero_grad() # 循环开始前清零
    
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        # 记录从上一个 batch 结束到当前 batch 数据加载完成的时间
        data_time.update(time.time() - end)
        
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        # 前向传播（使用混合精度）
        # 更新为 torch.amp.autocast
        with autocast(device_type='cuda', enabled=config['training'].get('mixed_precision', False)):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            # 损失除以累积步数
            loss = loss / accum_steps
        
        # 计算准确率 (记录的是当前批次的真实情况，不需要除以累积步数)
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        # .item() 是 PyTorch 提供的一个方法，用于从只包含一个元素的张量中提取 Python 标量值（如 float 或 int）
        losses.update(loss.item() * accum_steps, inputs.size(0)) # 还原为真实 Loss 记录
        top1.update(acc1.item(), inputs.size(0))
        top5.update(acc5.item(), inputs.size(0))
        
        # 反向传播
        if scaler is not None:
            # ✅ 情况一：启用了混合精度训练（Automatic Mixed Precision, AMP）
            
            # 1. 对 loss 进行缩放（scale），再进行反向传播
            #    - 原因：FP16（半精度）的数值范围有限，小梯度容易下溢（变为0）
            #    - scaler 会自动乘以一个 scale factor（如 2^16），把梯度“放大”到 FP16 能表示的范围
            #    - .backward() 计算的是 scaled loss 的梯度（也是 scaled 的）
            scaler.scale(loss).backward()
            
            # 2. 判断是否该执行参数更新：
            #    - (batch_idx + 1) % accum_steps == 0：达到梯度累积步数（例如每4步更新一次）
            #    - 或者到了最后一个 batch（即使不够 accum_steps，也要更新，避免丢弃最后的梯度）
            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloader):
                
                # 3. 【关键】如果启用了梯度裁剪（gradient clipping）
                if config['training'].get('gradient_clip', 0) > 0:
                    # 3.1 先对 optimizer 中的梯度进行 "unscale"（还原为原始尺度）
                    #     - 因为 clip_grad_norm_ 需要操作的是**真实梯度**，而不是被 scaler 放大后的梯度
                    #     - 如果不 unscale，裁剪阈值（如1.0）会作用在放大后的梯度上，导致裁剪过度！
                    scaler.unscale_(optimizer)
                    
                    # 3.2 执行梯度裁剪：将所有参数的梯度 L2 范数限制在 gradient_clip 以内
                    #     - 例如：gradient_clip=1.0 → 所有梯度的 sqrt(sum(g^2)) ≤ 1.0
                    #     - 目的：防止梯度爆炸，提升训练稳定性（尤其在 Transformer、RNN 中常用）
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'])
                
                # 4. 执行优化器 step（参数更新）
                #    - scaler.step() 内部会：
                #        a) 检查是否有 inf/NaN（FP16 容易出现）
                #        b) 如果正常，则调用 optimizer.step()
                #        c) 如果异常，则跳过本次更新（避免崩溃）
                scaler.step(optimizer)
                
                # 5. 更新 scaler 的 scale factor（动态调整）
                #    - 如果连续多次没有出现 inf/NaN，scale 会增大（更激进地用 FP16）
                #    - 如果出现 inf/NaN，scale 会减小（更保守）
                scaler.update()
                
                # 6. 清零梯度，开始下一轮梯度累积
                optimizer.zero_grad()

        else:
            # ❌ 情况二：未启用混合精度（普通 FP32 训练）
            
            # 1. 直接反向传播（loss 是原始值，梯度也是原始尺度）
            loss.backward()
            
            # 2. 同样判断是否该更新参数（梯度累积逻辑一致）
            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloader):
                
                # 3. 如果启用梯度裁剪，直接裁剪（无需 unscale，因为梯度本来就是原始尺度）
                if config['training'].get('gradient_clip', 0) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'])
                
                # 4. 执行参数更新
                optimizer.step()
                
                # 5. 清零梯度
                optimizer.zero_grad()
        
        # 学习率调度（如果是批次级别的）
        if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # 注意：如果使用梯度累积，通常 Scheduler 也应该按 step 更新，或者按 epoch 更新
            # 这里保持按 iter 更新，影响不大
            scheduler.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        # 显存清理
        if batch_idx % 50 == 0:
            torch.cuda.empty_cache()

        # 日志记录
        if batch_idx % config['logging']['log_freq'] == 0:
            lr = optimizer.param_groups[0]['lr']
            log_msg = (
                f'Epoch: [{epoch+1}/{config["training"]["epochs"]}][{batch_idx}/{len(dataloader)}]\t'
                f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                f'LR {lr:.6f}'
            )
            print(log_msg)
            if logger is not None:
                global_step = epoch * len(dataloader) + batch_idx
                logger.add_scalar('train/loss', losses.val, global_step)
                logger.add_scalar('train/acc1', top1.val, global_step)
                logger.add_scalar('train/lr', lr, global_step)
    
    return {
        'loss': losses.avg,
        'acc1': top1.avg,
        'acc5': top5.avg,
        'batch_time': batch_time.avg,
        'data_time': data_time.avg
    }

def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: Dict[str, Any],
    logger: Optional[SummaryWriter] = None,
    epoch: Optional[int] = None,
    phase: str = 'val'
) -> Dict[str, float]:
    """在验证集或测试集上评估模型"""
    model.eval()
    
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    end = time.time()
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            # 使用新的 amp api
            with autocast(device_type='cuda', enabled=config['training'].get('mixed_precision', False)):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            top1.update(acc1.item(), inputs.size(0))
            top5.update(acc5.item(), inputs.size(0))
            
            batch_time.update(time.time() - end)
            end = time.time()
    
    results = {
        'loss': losses.avg,
        'acc1': top1.avg,
        'acc5': top5.avg,
        'batch_time': batch_time.avg
    }
    
    if logger is not None and epoch is not None:
        logger.add_scalar(f'{phase}/loss', results['loss'], epoch)
        logger.add_scalar(f'{phase}/acc1', results['acc1'], epoch)
        logger.add_scalar(f'{phase}/acc5', results['acc5'], epoch)
    
    print(f'{phase.capitalize()} Results: Loss {results["loss"]:.4f}, Acc@1 {results["acc1"]:.3f}, Acc@5 {results["acc5"]:.3f}')
    
    return results

def main(config_path: str):
    # 1. 优化显存分配策略，防止碎片化 (必须在其他 torch 操作前设置)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    set_seed(config['training']['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # train.py (修改后的代码片段)
    # 创建目录
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_type = config['model']['type'] # 获取模型类型字符串
    # 在时间戳后、文件夹名中加入模型类型
    log_dir = Path(config['logging']['log_dir']) / f"{current_time}_{model_type}"
    checkpoint_dir = Path(config['logging']['checkpoint_dir']) / f"{current_time}_{model_type}"
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    with open(log_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)
    with open(checkpoint_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f)
    
    writer = None
    if config['logging']['use_tensorboard']:
        abs_log_dir = os.path.abspath(str(log_dir)).replace('\\', '/')
        os.makedirs(abs_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=abs_log_dir)
    
    print("Loading data...")
    # 获取配置中的目标尺寸
    target_size = tuple(config["training"]['img_shape'])
    print(f"Target Image Shape: {target_size}")

    # -------------------------------------------------------
    # 3. 系统兼容性处理 (Windows/Linux) - 模仿 test.py
    # -------------------------------------------------------
    is_windows = platform.system() == 'Windows'
    if is_windows:
        print("\n" + "!"*50)
        print("⚠️  WINDOWS SYSTEM DETECTED")
        print("   Forcing num_workers=0 to avoid multiprocessing pickle errors.")
        print("!"*50 + "\n")
        # Windows 下多进程 DataLoader 容易出错，强制设为单进程
        config['data']['num_workers'] = 0
    else:
        print(f"🐧 Linux/Other system detected. Using config num_workers: {config['data']['num_workers']}")

    dataloaders = load_data(
        data_dir=config['data']['root_dir'],
        batch_size=config['training']['batch_size'],
        val_ratio=config['data']['val_ratio'],
        test_ratio=config['data']['test_ratio'],
        num_workers=config['data']['num_workers'],
        target_size=target_size, # 使用配置文件中的尺寸，不再硬编码
        seed=config['training']['seed']
    )
    
    dataset = SpectrogramDataset(config['data']['root_dir'])
    num_classes = len(dataset.classes)
    
    if num_classes != config['training']['num_classes']:
        print(f"Warning: Config specifies {config['training']['num_classes']} classes, but dataset has {num_classes}. Updating.")
        config['training']['num_classes'] = num_classes
    
    print("Creating model...")
    model = create_model_from_config(config, device)
    
    criterion = nn.CrossEntropyLoss()
    
    # 优化器
    if config['training']['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
    elif config['training']['optimizer'] == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=config['training']['learning_rate'], momentum=0.9, weight_decay=config['training']['weight_decay'])
    else:
        raise ValueError(f"Unsupported optimizer: {config['training']['optimizer']}")
    
    # 学习率调度
    scheduler = None
    if config['training']['lr_scheduler'] == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['training']['epochs'], eta_min=1e-6)
    elif config['training']['lr_scheduler'] == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif config['training']['lr_scheduler'] == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5)
    
    # GradScaler 更新
    scaler = None
    if config['training'].get('mixed_precision', False) and device.type == 'cuda':
        scaler = GradScaler('cuda') # 显式指定 device
    
    # 恢复训练
    start_epoch = 0
    best_acc = 0.0
    if config.get('resume', None):
        checkpoint_path = config['resume']
        if os.path.exists(checkpoint_path):
            checkpoint = load_checkpoint(checkpoint_path, model, optimizer, scheduler)
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint.get('best_acc', 0.0)
            print(f"Resuming from epoch {start_epoch}, best acc: {best_acc:.4f}")
        else:
            print("Checkpoint not found. Starting from scratch.")
    
    print(f"Starting training with effective batch size: {config['training']['batch_size'] * config['training'].get('accumulation_steps', 1)}")
    training_start_time = time.time()
    
    for epoch in range(start_epoch, config['training']['epochs']):
        epoch_start_time = time.time()
        
        train_results = train_one_epoch(
            model=model,
            dataloader=dataloaders['train'],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            epoch=epoch,
            config=config,
            scaler=scaler,
            scheduler=scheduler if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) else None,
            logger=writer
        )
        
        # 评估
        if (epoch + 1) % config['logging']['eval_freq'] == 0:
            val_results = evaluate(
                model=model,
                dataloader=dataloaders['val'],
                criterion=criterion,
                device=device,
                config=config,
                logger=writer,
                epoch=epoch,
                phase='val'
            )
            
            if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_results['acc1'])
            
            if val_results['acc1'] > best_acc:
                best_acc = val_results['acc1']
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                    'best_acc': best_acc,
                    'config': config
                }, checkpoint_dir / 'best_model.pth')
                print(f"New best model saved: {best_acc:.4f}")
        
        if (epoch + 1) % config['logging']['save_freq'] == 0:
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_acc': best_acc
            }, checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        print(f"Epoch [{epoch+1}/{config['training']['epochs']}] Time: {time.time() - epoch_start_time:.2f}s")
    
    # 测试
    print("Evaluating best model...")
    best_path = checkpoint_dir / 'best_model.pth'
    if best_path.exists():
        best_checkpoint = torch.load(best_path)
        model.load_state_dict(best_checkpoint['model_state_dict'])
        test_results = evaluate(model, dataloaders['test'], criterion, device, config, writer, phase='test')
        
        results = {
            'best_val_acc': best_acc,
            'test_acc': test_results['acc1'],
            'config': config
        }
        with open(log_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=4)
        print("Test results saved.")
    
    if writer: writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    
    if args.resume:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        config['resume'] = args.resume
    
    main(args.config)