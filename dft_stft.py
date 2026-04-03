import h5py
import numpy as np
import matplotlib.pyplot as plt

# ================================
# 1. 参数配置 (与原脚本保持一致)
# ================================
FILE_PATH = "F:\\无人机数据集\\DroneRFa\\T0000_D00_S0000.mat"  # <--- 请在此替换为您要测试的 .mat 文件路径

FS = 100e6                   # 采样率 100 MHz
NPERSEG = 2048               # STFT 窗口长度
NOVERLAP = 1024              # STFT 重叠长度
SEGMENT_LENGTH = int(5*1e6)  # 分析前 5M 个采样点，保障内存与计算效率

# ================================
# 2. 核心算法函数
# ================================
def compute_stft_amp(iq_segment, nperseg=NPERSEG, noverlap=NOVERLAP):
    """提取自您的代码：计算 STFT 幅度谱(dB)"""
    adding = nperseg - noverlap
    time_bins = int((len(iq_segment) - nperseg) / adding)
    if time_bins <= 0: return None
    
    amp_map = np.zeros((time_bins, nperseg), dtype=np.float32)
    window = np.hamming(nperseg).astype(np.float32)
    
    for i in range(time_bins):
        start = i * adding
        end = start + nperseg
        iq_seg = iq_segment[start:end]
        iq_windowed = iq_seg * window
        
        # FFT 并做频移
        x_fft = np.fft.fft(iq_windowed) / (nperseg - 1)
        x_fft_shifted = np.fft.fftshift(x_fft)
        amp_map[i] = 10 * np.log10(np.abs(x_fft_shifted) + 1e-9)
        
    return amp_map

def compute_dft_amp(iq_segment):
    """计算全局 DFT 幅度谱(dB)"""
    # 计算全段 FFT
    dft_result = np.fft.fft(iq_segment) / len(iq_segment)
    dft_shifted = np.fft.fftshift(dft_result)
    dft_amp = 10 * np.log10(np.abs(dft_shifted) + 1e-9)
    return dft_amp

# ================================
# 3. 数据读取与处理主程序
# ================================
def main():
    print(f"Loading {FILE_PATH}...")
    with h5py.File(FILE_PATH, 'r') as f:
        # 默认采用第一个 IQ 通道 (RF0)
        ds_i = f['RF0_I']
        ds_q = f['RF0_Q']
        
        # 兼容 h5py 不同维度 shape 的安全读取
        if len(ds_i.shape) == 1:
            r_i = ds_i[:SEGMENT_LENGTH]
            r_q = ds_q[:SEGMENT_LENGTH]
        elif ds_i.shape[0] > ds_i.shape[1]:
            r_i = ds_i[:SEGMENT_LENGTH].flatten()
            r_q = ds_q[:SEGMENT_LENGTH].flatten()
        else:
            r_i = ds_i[0, :SEGMENT_LENGTH]
            r_q = ds_q[0, :SEGMENT_LENGTH]
            
        iq_segment = r_i.astype(np.float32) + 1j * r_q.astype(np.float32)

    print("Computing DFT...")
    dft_amp = compute_dft_amp(iq_segment)
    
    print("Computing STFT...")
    stft_amp = compute_stft_amp(iq_segment)
    
    # 构造学术坐标轴 (频域统一切换为 MHz，时域统一切换为 ms 毫秒)
    freqs = np.linspace(-FS/2, FS/2, len(dft_amp)) / 1e6      # DFT 频率轴 (MHz)
    freqs_stft = np.linspace(-FS/2, FS/2, NPERSEG) / 1e6       # STFT 频率轴 (MHz)
    time_bins = stft_amp.shape[0]
    times_stft = np.linspace(0, len(iq_segment)/FS, time_bins) * 1000  # STFT 时域 (ms)

    # ================================
    # 4. 论文级可视化制图 (仅展示不保存)
    # ================================
    print("Plotting figure...")
    # 可根据需要更改字体，这里默认使用学术常见的 Times New Roman
    plt.rcParams.update({'font.size': 12, 'font.family': 'Times New Roman'})
    
    fig = plt.figure(figsize=(10, 8))
    
    # --- (1) 绘制 DFT 全局频谱图 ---
    ax1 = fig.add_subplot(2, 1, 1)
    # 如果您发现 5M 个点绘制导致 matplotlib 界面卡顿，可利用切片降采样，如: freqs[::100], dft_amp[::100]
    ax1.plot(freqs, dft_amp, color='#1f77b4', linewidth=0.5) 
    ax1.set_title('Discrete Fourier Transform (DFT) Spectrum', fontweight='bold')
    ax1.set_xlabel('Frequency (MHz)')
    ax1.set_ylabel('Magnitude (dB)')
    ax1.set_xlim([-FS/2/1e6, FS/2/1e6])
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # --- (2) 绘制 STFT 时频图 ---
    ax2 = fig.add_subplot(2, 1, 2)
    # 注意 STFT 矩阵转置 (.T) 以匹配常规看图习惯：X 轴为时间，Y 轴为频率
    im = ax2.imshow(stft_amp.T, aspect='auto', origin='lower', cmap='viridis',
                    extent=[times_stft[0], times_stft[-1], freqs_stft[0], freqs_stft[-1]])
    ax2.set_title('Short-Time Fourier Transform (STFT) Spectrogram', fontweight='bold')
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Frequency (MHz)')
    ax2.set_xlim([times_stft[0], times_stft[-1]])
    ax2.set_ylim([-FS/2/1e6, FS/2/1e6])
    
    # 调整布局与增加右侧 Colorbar 标尺
    cbar = fig.colorbar(im, ax=ax2, pad=0.02)
    cbar.set_label('Magnitude (dB)')
    
    plt.tight_layout()
    plt.show()  # <--- 仅展示对比窗口，不保存任何实体文件

if __name__ == '__main__':
    main()