import os

# === 关键修正 1：限制 NumPy/MKL 的内部多线程 ===
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import h5py
import numpy as np
import re
from skimage.transform import resize
from tqdm import tqdm
from multiprocessing import Pool, cpu_count, freeze_support
import zlib
import json
import gc

# ----------------------------
# 1. 配置参数
# ----------------------------
DATA_ROOT = "F:\\无人机数据集\\DroneRFa"

# === 修改点 A：输出父目录 ===
# 这里只写父目录，脚本会自动在下面创建 DroneRFa_STFT_None, DroneRFa_STFT_-20dB 等文件夹
OUTPUT_PARENT_DIR = "D:\\桌面\\DroneRFa_STFT" 
OUTPUT_FOLDER_PREFIX = "DroneRFa_STFT"

# === 修改点 B：信噪比列表 ===
# 可以是一个值 (例如 -20 或 None)，也可以是一个列表 (例如 [None, -20, 15])
# None 表示不加噪声（纯净信号）
SNR_THRESHOLD = [-20, -15, -10, -5, 0, 5, 10, 15, 20, None] 

FS = 100e6
NPERSEG = 2048
NOVERLAP = 1024
SEGMENT_LENGTH = int(5*1e6)
MAX_SEGMENTS_PER_FILE = 500
TARGET_SIZE = (512, 512)
RANDOM_SEED = 42
SAVE_DTYPE = np.float16

# ----------------------------
# 2. 辅助映射与函数
# ----------------------------
type_to_label = {
    "T0000": 0, "T0001": 1, "T0010": 2, "T0011": 3, "T0100": 4,
    "T0101": 5, "T0110": 6, "T0111": 7, "T1000": 8, "T1001": 9,
    "T1010": 10, "T1011": 11, "T1100": 12, "T1101": 13, "T1110": 14,
    "T1111": 15, "T10000": 16, "T10001": 17, "T10010": 18, "T10011": 19,
    "T10100": 20, "T10101": 21, "T10110": 22, "T10111": 23, "T11000": 24,
}

DRONE_CHANNEL_MAP = {
    k: (1 if k in ["T1010", "T1100", "T1111"] else 0)
    for k in type_to_label.keys()
}

def extract_type_from_filename(filename):
    match = re.search('T\\d+', filename)
    if match:
        return match.group(0)
    return "Unknown"

def safe_read_slice(dataset, start, end):
    """内存安全读取"""
    shape = dataset.shape
    if len(shape) == 1: return dataset[start:end]
    rows, cols = shape
    if rows > cols: return dataset[start:end].flatten()
    else: return dataset[0, start:end]

def compute_stft_amp(iq_segment, nperseg=NPERSEG, noverlap=NOVERLAP, fs=FS):
    """计算幅度谱(dB)"""
    adding = nperseg - noverlap
    time_bins = int((len(iq_segment) - nperseg) / adding)
    if time_bins <= 0:
        return None
    
    amp_map = np.zeros((time_bins, nperseg), dtype=np.float32)
    window = np.hamming(nperseg).astype(np.float32)
    
    for i in range(time_bins):
        start = i * adding
        end = start + nperseg
        iq_seg = iq_segment[start:end]
        iq_windowed = iq_seg * window
        x_fft = np.fft.fft(iq_windowed) / (nperseg - 1)
        x_fft_shifted = np.fft.fftshift(x_fft)
        amp_map[i] = 10 * np.log10(np.abs(x_fft_shifted) + 1e-9)
    
    return amp_map

def normalize(x):
    """归一化到 [0, 1]"""
    x_min, x_max = x.min(), x.max()
    if x_max - x_min < 1e-10: return np.zeros_like(x)
    return (x - x_min) / (x_max - x_min)

def get_output_folder_path(parent_dir, snr_val):
    """根据SNR值生成对应的文件夹名称"""
    if snr_val is None:
        folder_name = f"{OUTPUT_FOLDER_PREFIX}_None"
    else:
        folder_name = f"{OUTPUT_FOLDER_PREFIX}_{snr_val}dB"
    return os.path.join(parent_dir, folder_name)

# ----------------------------
# 3. 核心处理函数
# ----------------------------
def process_single_file(file_name):
    # 确保 snr_thresholds 是一个列表，方便统一循环
    snr_list = SNR_THRESHOLD if isinstance(SNR_THRESHOLD, list) else [SNR_THRESHOLD]

    file_path = os.path.join(DATA_ROOT, file_name)
    drone_type = extract_type_from_filename(file_name)
    label = type_to_label.get(drone_type, -1)
    
    saved_count = 0
    skipped_count = 0

    if label == -1:
        return file_name, 0, 1, "Unknown Label"

    preferred_ch = DRONE_CHANNEL_MAP.get(drone_type, 0)
    
    try:
        with h5py.File(file_path, 'r') as f:
            if preferred_ch == 0:
                ds_i, ds_q = f['RF0_I'], f['RF0_Q']
            else:
                ds_i, ds_q = f['RF1_I'], f['RF1_Q']
                
            total_points = max(ds_i.shape)
            num_segments = min(MAX_SEGMENTS_PER_FILE, total_points // SEGMENT_LENGTH)
            
            for i in range(num_segments):
                try:
                    start = i * SEGMENT_LENGTH
                    end = start + SEGMENT_LENGTH
                    
                    # 1. 读取原始干净数据 (Clean Raw Data)
                    r_i = safe_read_slice(ds_i, start, end).astype(np.float32, copy=False)
                    r_q = safe_read_slice(ds_q, start, end).astype(np.float32, copy=False)
                    clean_segment = r_i + 1j * r_q
                    del r_i, r_q
                    
                    # 2. 遍历所有需要的 SNR，分别生成数据
                    for snr_val in snr_list:
                        # === 修改点 C：随机种子计算 (加入切片索引 i) ===
                        # 种子 = 基础种子 + 文件名哈希 + SNR哈希 + 切片索引
                        # 
                        # 这样设计的四个保证：
                        #   1. 文件独立性：不同文件名生成的哈希不同，确保文件间噪声不同。
                        #   2. SNR独立性：同一文件在不同信噪比(如 -20dB 和 15dB)下，噪声模式不同。
                        #   3. 切片独立性：关键！通过 (+ i)，确保同一文件的不同时间片段(Segment)
                        #      叠加的噪声矩阵是随机变化的，避免所有切片出现“静态噪声纹理”。
                        #   4. 可复现性：所有变量(文件名、SNR、i)都是确定的，任何时候运行结果一致。
                        
                        snr_hash = zlib.adler32(str(snr_val).encode()) & 0xffffffff
                        file_hash = zlib.adler32(file_name.encode()) & 0xffffffff
                        
                        # 组合所有因子生成最终种子
                        local_seed = RANDOM_SEED + file_hash + snr_hash + i
                        np.random.seed(local_seed)

                        # 准备当前处理的数据 (如果是加噪，需要复制一份以免污染 clean_segment)
                        if snr_val is not None:
                            # 计算信号功率
                            signal_power = np.mean(np.abs(clean_segment) **2)
                            if signal_power < 1e-12:
                                noise_power = 1e-12
                            else:
                                noise_power = signal_power / (10** (snr_val / 10))
                            
                            # 生成噪声
                            noise = (np.random.normal(0, np.sqrt(noise_power / 2), size=clean_segment.shape).astype(np.float32) + 
                                     1j * np.random.normal(0, np.sqrt(noise_power / 2), size=clean_segment.shape).astype(np.float32))
                            
                            # 创建加噪后的信号 (这里会分配新内存，大小与 segment 一样)
                            process_segment = clean_segment + noise
                            del noise
                        else:
                            # 如果是 None，直接使用 clean_segment (无噪声)
                            # 必须 copy 吗？compute_stft 只读不写，所以可以直接用引用
                            process_segment = clean_segment

                        # --- STFT 处理 ---
                        amp_map = compute_stft_amp(process_segment)
                        
                        # 如果分配了临时加噪数据，用完即删
                        if snr_val is not None:
                            del process_segment
                        
                        if amp_map is None:
                            skipped_count += 1
                            continue
                        
                        # Resize
                        amp_resized = resize(amp_map, TARGET_SIZE, mode='reflect', anti_aliasing=True).astype(np.float32)
                        del amp_map
                        
                        # Normalize & Save
                        amp_final = normalize(amp_resized).astype(SAVE_DTYPE)
                        
                        # === 修改点 D：动态生成保存路径 ===
                        current_output_root = get_output_folder_path(OUTPUT_PARENT_DIR, snr_val)
                        subdir = os.path.join(current_output_root, drone_type)
                        # 注意：多进程中makedirs可能竞争，但在 Windows Pool模式下通常安全，或预先创建
                        os.makedirs(subdir, exist_ok=True)
                        
                        save_name = f"{os.path.splitext(file_name)[0]}_seg{i}.npy"
                        save_path = os.path.join(subdir, save_name)
                        
                        np.save(save_path, amp_final)
                        saved_count += 1
                        
                    # 循环完所有 SNR 后，清理原始干净数据
                    del clean_segment
                    
                    # 垃圾回收
                    if i % 5 == 0: 
                        gc.collect()

                except MemoryError:
                    print(f"OOM skipping segment {i} in {file_name}")
                    if 'clean_segment' in locals(): del clean_segment
                    if 'process_segment' in locals(): del process_segment
                    gc.collect()
                    skipped_count += 1
                    continue
                
    except Exception as e:
        return file_name, saved_count, skipped_count + 1, str(e)

    return file_name, saved_count, skipped_count, None

# ----------------------------
# 4. 主执行入口
# ----------------------------
if __name__ == '__main__':
    freeze_support()
    
    # 确保配置正确
    snr_list = SNR_THRESHOLD if isinstance(SNR_THRESHOLD, list) else [SNR_THRESHOLD]
    
    # === 预先创建所有输出文件夹并保存配置 ===
    print("Initializing output directories...")
    dtype_name = str(np.dtype(SAVE_DTYPE).name)
    
    for snr_val in snr_list:
        target_dir = get_output_folder_path(OUTPUT_PARENT_DIR, snr_val)
        os.makedirs(target_dir, exist_ok=True)
        
        # 为每个数据集单独保存一份 config
        config_path = os.path.join(target_dir, "dataset_config.txt")
        config_info = {
            "DESCRIPTION": f"DroneRFa STFT Dataset (SNR={snr_val})",
            "FS": FS, "NPERSEG": NPERSEG, "NOVERLAP": NOVERLAP,
            "SEGMENT_LENGTH": SEGMENT_LENGTH, "TARGET_SIZE": TARGET_SIZE,
            "CURRENT_SNR": snr_val, # 当前文件夹对应的SNR
            "ALL_SNRS_CONFIGURED": snr_list,
            "RANDOM_SEED_BASE": RANDOM_SEED,
            "SAVE_DTYPE": dtype_name, "LABEL_MAP": type_to_label
        }
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_info, f, indent=4)
        print(f" -> Prepared: {target_dir}")

    file_list = [f for f in os.listdir(DATA_ROOT) if f.endswith('.mat')]
    file_list.sort()
    
    # 进程数设置
    safe_processes = max(1, int(cpu_count() - 2))
    
    print("-" * 30)
    print(f"Source Files: {len(file_list)}")
    print(f"SNR Targets : {snr_list}")
    print(f"Processes   : {safe_processes}")
    print(f"Data Type   : {dtype_name}")
    print("-" * 30)

    total_saved = 0
    total_skipped = 0

    with Pool(processes=safe_processes) as pool:
        results = list(tqdm(pool.imap_unordered(process_single_file, file_list), total=len(file_list), desc="Processing"))
        
        for res in results:
            fname, s, k, err = res
            total_saved += s
            total_skipped += k
            if err:
                print(f"Error in {fname}: {err}")

    print("-" * 30)
    print(f"All Done! Total Saved (Cumulative): {total_saved}, Total Skipped: {total_skipped}")