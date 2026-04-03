import os
import numpy as np
import matplotlib.pyplot as plt
import glob

# ----------------------------
# 配置参数
# ----------------------------
# 这里填写你上一段代码中的 OUTPUT_DIR 路径
INPUT_DIR = "D:\\graduation_design\\DroneRFb-Spectra\\Data\\4" 

class NPYViewer:
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.file_list = []
        self.current_index = 0
        
        # 1. 递归查找所有 .npy 文件
        print(f"Searching for .npy files in {root_dir} ...")
        # 使用 glob 递归查找所有子目录下的 .npy 文件
        search_path = os.path.join(root_dir, "**", "*.npy")
        self.file_list = glob.glob(search_path, recursive=True)
        self.file_list.sort() # 排序保证顺序一致
        
        self.total_files = len(self.file_list)
        
        if self.total_files == 0:
            print(f"Error: No .npy files found in {root_dir}")
            return

        print(f"Found {self.total_files} files.")
        print("Controls: [d] Next, [a] Previous, [q] Quit")

        # 2. 初始化绘图窗口
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.im_obj = None # 用于更新图像对象
        
        # 3. 绑定按键事件
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        # 4. 显示第一张图
        self.update_plot()
        plt.show()

    def load_data(self, file_path):
        """读取 npy 文件 - 现在直接读取数组"""
        try:
            # 直接加载数组，不需要 .item()
            img_data = np.load(file_path)
            return img_data
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None

    def update_plot(self):
        """更新图像显示"""
        if self.total_files == 0: return

        file_path = self.file_list[self.current_index]
        img_data = self.load_data(file_path)
        
        if img_data is None:
            return

        # 如果是 float16，matplotlib 通常能处理，但转为 float32 更稳妥
        if img_data.dtype == np.float16:
            img_data = img_data.astype(np.float32)

        # 清除当前轴的内容
        self.ax.clear()
        
        # 显示图像 
        # 注意：如果数组是复数，imshow 会报错，通常STFT幅值应该是实数。
        # origin='lower' 是为了让频率轴低频在下，通常STFT是这样看的
        im = self.ax.imshow(img_data, cmap='inferno', origin='lower', aspect='auto')
        
        # 设置标题信息 (因为没有字典，只显示文件名和索引)
        file_name = os.path.basename(file_path)
        title_str = (f"[{self.current_index + 1}/{self.total_files}]\n"
                     f"File: {file_name}\n"
                     f"Shape: {img_data.shape} | Dtype: {img_data.dtype}")
        self.ax.set_title(title_str, fontsize=10)
        
        # 移除坐标轴刻度让看起来更像图片（可选）
        self.ax.axis('off') 
        
        self.fig.canvas.draw()

    def on_key(self, event):
        """键盘回调函数"""
        if event.key in ['d', 'right']:
            self.current_index = (self.current_index + 1) % self.total_files
            self.update_plot()
        elif event.key in ['a', 'left']:
            self.current_index = (self.current_index - 1 + self.total_files) % self.total_files
            self.update_plot()
        elif event.key in ['q', 'escape']:
            plt.close(self.fig)

if __name__ == "__main__":
    # 确保路径存在
    if os.path.exists(INPUT_DIR):
        viewer = NPYViewer(INPUT_DIR)
    else:
        print(f"Path does not exist: {INPUT_DIR}")