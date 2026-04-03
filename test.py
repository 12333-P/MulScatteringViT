import os
import sys
import yaml
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
import warnings
import platform  # 用于检测操作系统 (Windows/Linux)
from datetime import datetime  # 用于生成基于时间的文件名
from tqdm import tqdm  # 引入进度条库
import time  # 【新增】用于时间统计

# -----------------------------------------------------------
# 1. 导入项目模块
# -----------------------------------------------------------
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_load import load_data, SpectrogramDataset
from model_factory import create_model_from_config

# -----------------------------------------------------------
# 辅助函数
# -----------------------------------------------------------
def set_seed(seed: int):
    """设置所有随机数种子，确保结果的可复现性"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def plot_confusion_matrix(cm, class_names, output_path):
    """绘制并保存混淆矩阵图片"""
    plt.figure(figsize=(14, 12))
    is_float = np.issubdtype(cm.dtype, np.floating)
    fmt = '.2f' if is_float else 'd'
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 8})
    
    plt.title('Confusion Matrix' + (' (Normalized)' if is_float else ''), fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Confusion Matrix saved to {output_path}")

# -----------------------------------------------------------
# 【新增】模型效率基准测试函数
# -----------------------------------------------------------
def benchmark_efficiency(model, device, input_size, batch_size=1, num_warmup=50, num_test=200):
    """
    评估模型的参数量、FLOPs 以及推理速度
    :param model: 已加载的模型
    :param device: 运行设备
    :param input_size: 输入张量形状 (C, H, W)
    :param batch_size: 测试时的 batch size，通常测速度用 1
    :return: 包含各项指标的字典
    """
    print(f"\n🚀 Starting Model Efficiency Benchmark...")
    
    # 1. 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 2. FLOPs 计算 (使用 ptflops)
    flops_str = "N/A"
    try:
        from ptflops import get_model_complexity_info
        # ptflops 不需要 dummy_input，只需要 input_res (注意：不包含 batch 维度)
        # input_size 是 (C, H, W)，正是 ptflops 需要的格式
        macs, params = get_model_complexity_info(model, input_size, as_strings=False, 
                                               print_per_layer_stat=False, verbose=False)
        # macs 通常是乘加累积数，近似等于 FLOPs / 2，但在论文中常直接用 MACs 代表计算量
        flops_str = f"{macs / 1e9:.3f} G" 
    except ImportError:
        flops_str = "N/A (Install 'ptflops')"
        print("⚠️  ptflops not installed.")
    except Exception as e:
        print(f"⚠️  FLOPs calculation failed: {e}")

    # 3. 推理速度测试
    model.eval()
    dummy_input = torch.randn(batch_size, *input_size).to(device)
    
    # 3.1 预热 (Warm-up)
    # GPU 在初次运行时需要初始化 CUDA kernel，预热可以消除这部分开销
    print(f"   Warm-up ({num_warmup} steps)...")
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
    
    # 3.2 计时测试
    print(f"   Timing ({num_test} steps)...")
    
    # 确保 GPU 操作同步
    if device.type == 'cuda':
        torch.cuda.synchronize()
        
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_test):
            _ = model(dummy_input)
            
    if device.type == 'cuda':
        torch.cuda.synchronize()
        
    end_time = time.time()
    
    # 3.3 指标计算
    total_time = end_time - start_time
    latency_ms = (total_time / num_test) * 1000  # 毫秒/样本
    throughput = (num_test * batch_size) / total_time # 样本/秒
    
    metrics = {
        "Total Params": f"{total_params / 1e6:.2f} M",
        "Trainable Params": f"{trainable_params / 1e6:.2f} M",
        "FLOPs": flops_str,
        "Inference Latency": f"{latency_ms:.2f} ms/sample",
        "Throughput": f"{throughput:.2f} samples/sec"
    }
    
    # 打印结果到控制台
    print("-" * 40)
    for k, v in metrics.items():
        print(f"   {k}: {v}")
    print("-" * 40 + "\n")
    
    return metrics

# -----------------------------------------------------------
# 主测试逻辑
# -----------------------------------------------------------
def run_test(config_path, checkpoint_path, output_root='test_results'):

    # 1. 读取 YAML 配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    model_type = config['model']['type']
    
    # 2. 自动生成输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(output_root) / f"{timestamp}_{model_type}" 
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Output directory created at: {output_dir}")
    # 检测是否有 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print(f"Setting seed to {config['training']['seed']}...")
    set_seed(config['training']['seed'])
    
    # 3. 系统兼容性处理 (Windows/Linux)
    is_windows = platform.system() == 'Windows'
    if is_windows:
        print("\n" + "!"*50)
        print("⚠️  WINDOWS SYSTEM DETECTED")
        print("   Forcing num_workers=0 to avoid multiprocessing pickle errors.")
        print("!"*50 + "\n")
        config['data']['num_workers'] = 0
    else:
        print(f"🐧 Linux/Other system detected. Using config num_workers: {config['data']['num_workers']}")

    # 4. 加载数据
    print("Loading data...")
    dataloaders = load_data(
        data_dir=config['data']['root_dir'],
        batch_size=config['training']['batch_size'],
        val_ratio=config['data']['val_ratio'],
        test_ratio=config['data']['test_ratio'],
        num_workers=config['data']['num_workers'], 
        seed=config['training']['seed']
    )
    test_loader = dataloaders['test']
    
    # 获取类别名称
    full_dataset = SpectrogramDataset(config['data']['root_dir'])
    class_names = full_dataset.classes
    print(f"Classes found ({len(class_names)}): {class_names}")
    config['training']['num_classes'] = len(class_names)
    
    # 5. 创建模型并加载训练好的权重
    print("Creating model and loading weights...")
    model = create_model_from_config(config, device)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    # 加载 .pth 文件
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    # 清洗 state_dict 键名
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "") 
        new_state_dict[name] = v
    
    model.load_state_dict(new_state_dict)
    model.eval() # 切换到评估模式
    
    # -----------------------------------------------------------
    # 【新增】执行模型效率基准测试
    # -----------------------------------------------------------
    # 解析输入尺寸用于测试 (C, H, W)
    in_channels = config['training'].get('in_channels', 1)
    img_h, img_w = config['training']['img_shape']
    input_size = (in_channels, img_h, img_w)
    
    efficiency_metrics = benchmark_efficiency(model, device, input_size)
    # -----------------------------------------------------------

    # 6. 推理过程 (带进度条) - 保持原有逻辑不变
    all_preds = []
    all_targets = []
    
    print(f"Starting evaluation on {len(test_loader.dataset)} samples...")
    test_pbar = tqdm(test_loader, desc="Testing Progress", unit="batch")
    
    with torch.no_grad(): 
        for inputs, targets in test_pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(inputs)
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # 7. 计算评估指标
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    cm = confusion_matrix(all_targets, all_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    
    correct = (all_preds == all_targets).sum()
    acc = correct / len(all_targets)
    
    # 8. 输出与保存结果
    print("\n" + "="*50)
    print(f"Test Accuracy (Top-1): {acc:.4f}")
    print("="*50)
    
    # 保存文本结果
    txt_path = output_dir / 'test_results.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Checkpoint Used: {checkpoint_path}\n")
        f.write(f"OS Platform: {platform.system()}\n")
        f.write(f"Device: {device}\n\n")
        
        # 【新增】将效率指标写入文件
        f.write("="*30 + "\n")
        f.write("Model Efficiency Metrics:\n")
        f.write("="*30 + "\n")
        for k, v in efficiency_metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\n")
        
        f.write("="*30 + "\n")
        f.write("Evaluation Results:\n")
        f.write("="*30 + "\n")
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write(report)
        f.write("\n\n")
        f.write("="*30 + "\n")
        f.write("Confusion Matrix (Raw Counts):\n")
        f.write("="*30 + "\n")
        f.write(str(cm))
    
    # 绘制并保存混淆矩阵图片
    plot_confusion_matrix(cm, class_names, output_dir / 'confusion_matrix.png')
    plot_confusion_matrix(cm_normalized, class_names, output_dir / 'confusion_matrix_normalized.png')
    
    print(f"✅ All results saved to directory: {output_dir}")

if __name__ == "__main__":
    # 定义命令行参数
    parser = argparse.ArgumentParser(description="Evaluate ScatteringViT Model")
    parser.add_argument('--config', type=str, required=True, help='训练时使用的 config.yaml 路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型权重文件 (.pth) 路径')
    parser.add_argument('--output_root', type=str, default='test_results', help='结果保存的根目录')
    
    args = parser.parse_args()
    
    # 执行测试函数
    run_test(args.config, args.checkpoint, args.output_root)