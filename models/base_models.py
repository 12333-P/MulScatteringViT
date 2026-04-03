import types
import torch
import torch.nn as nn
from kymatio.torch import Scattering2D, Scattering2DMul

from .create_filters import morlets, update_psi, create_filters_params_random, create_filters_params, update_wavelets_psi

class InvalidInitializationException(Exception):
    """Error thrown when an invalid initialization scheme is passed"""
    pass

class InvalidParameterizationException(Exception):
    """Error thrown when an invalid parameterization scheme is passed"""
    pass
    
class sn_Identity(nn.Module):
    """Identity nn.Module for identity"""
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.n_coefficients = 1

    def forward(self, x):
        return x
        

def _register_single_filter(self, v, n):
    self.register_buffer('tensor' + str(n), v)

class sn_ScatteringBase(Scattering2D):
    """
    一个可学习的散射网络 nn.Module

    参数:
        learnable -- 滤波器是否应成为该模型的可学习参数
        J -- 散射的尺度（目前始终为 2）
        N -- 输入图像的高度
        M -- 输入图像的宽度
        initialization -- 初始化类型：['Tight-Frame' 或 'Random']
        seed -- 用于初始化参数的随机种子
    """

    def __str__(self):
        """
        定义对象的字符串表示形式，用于打印或日志记录。
        """
        # 如果滤波器可学习，标记为 L (Learnable)，否则为 NL (Non-Learnable)
        tempL = " L" if self.learnable else "NL"
        # 如果初始化为 Tight-Frame，标记为 TF，否则为 R (Random)
        tempI = "TF" if self.initialization == 'Tight-Frame' else "R"
        return f"{tempI} {tempL}"


    def __init__(self, J, L, N, M, second_order, initialization, seed,
                 learnable=True, lr_orientation=0.1,
                 lr_scattering=0.1, monitor_filters=True,
                 filter_video=False, parameterization='canonical'):
        """
        sn_ScatteringBase 类的构造函数。

        该函数初始化散射网络的基本参数，设置可学习参数，
        并根据指定的初始化方式和参数化方法创建和注册滤波器。

        参数:
            J -- 散射的尺度 (目前始终为 2)
            N -- 输入图像的高度
            M -- 输入图像的宽度
            second_order -- 是否计算二阶散射系数
            initialization -- 滤波器初始化方式 ('Tight-Frame' 或 'Random')
            seed -- 随机种子
            learnable -- 滤波器是否可学习 (默认 True)
            lr_orientation -- 方向参数的学习率 (默认 0.1)
            lr_scattering -- 除方向外其他散射参数的学习率 (默认 0.1)
            monitor_filters -- 是否监控滤波器 (功能未在此代码中详述)
            filter_video -- 是否为视频处理设计 (功能未在此代码中详述)
            parameterization -- 滤波器参数化方式 ('canonical', 'pixelwise', 'equivariant') (默认 'canonical')
        """
        # 调用父类 Scattering2D 的构造函数，初始化基本的散射变换
        # 注意：Scattering2D 通常接受 (H, W) 格式，这里传入 (M, N) 可能需要确认 kymatio 的约定
        super(sn_ScatteringBase, self).__init__(J=J, L=L, shape=(M, N))

        # --- 保存初始化参数 ---
        self.second_order = second_order
        self.learnable = learnable # 滤波器是否可学习
        self.initialization = initialization # 初始化类型
        self.lr_scattering = lr_scattering # 散射参数的学习率
        self.lr_orientation = lr_orientation # 方向参数的学习率
        # 用于后续计算或归一化
        self.M_coefficient = self.M / (2 ** self.J)
        self.N_coefficient = self.N / (2 ** self.J)
        self.parameterization = parameterization # 参数化方式
        self.scatteringTrain = True # 用于控制散射层的训练状态

        self.L = L

        # --- 计算预期输出的系数数量 ---
        if second_order:
            # 仅一阶和二阶散射系数
            self.n_coefficients = L * L * J * (J - 1) // 2
        else:
            # 一阶、二阶散射系数 + 直流分量 (S0) + 一阶 S1 系数
            self.n_coefficients = L * L * J * (J - 1) // 2 + 1 + L * J

        # --- 根据参数化方式设置内部标志 ---
        self.set_parameterization()

        # --- 根据初始化方式创建滤波器参数 ---
        if initialization == "Tight-Frame":
            # 使用 Tight-Frame 方式初始化参数
            self.params_filters = create_filters_params(J, L, learnable, self.equivariant)
        elif initialization == "Random":
            # 使用随机方式初始化参数
            self.params_filters = create_filters_params_random(J, L, learnable, self.equivariant)
        else:
            # 如果初始化方式不合法，抛出异常
            raise InvalidInitializationException(f"Invalid initialization type: {initialization}")


        # --- 创建一个网格用于后续滤波器更新 ---
        # 计算经过填充后的形状 (M_padded, N_padded)
        shape = (self.M_padded, self.N_padded,)
        # 创建一个网格，用于滤波器的计算
        ranges = [torch.arange(-(s // 2), -(s // 2) + s, dtype=torch.float) for s in shape]
        grid = torch.stack(torch.meshgrid(*ranges, indexing='ij'), 0) # indexing='ij' 确保与 numpy 一致

        # --- 更新 psi (母小波) 滤波器 ---
        # 调用辅助函数，根据初始参数和网格更新 psi 滤波器
        self.psi, wavelets = update_wavelets_psi(J, L, self.psi, shape, self.params_filters, self.equivariant)
        # 记录滤波器的总数量
        self.filterNum = wavelets.shape[2]

        # --- 将 _register_single_filter 方法动态绑定到实例 ---
        self.register_single_filter = types.MethodType(_register_single_filter, self)
        # 调用方法注册所有滤波器 (具体实现依赖于 _register_single_filter)
        self.register_filters()

        # --- 根据 learnable 标志，将参数注册为 Parameter 或 Buffer ---
        if learnable:
            if self.pixelwise:
                # 如果是 pixelwise 参数化，wavelets 本身作为参数
                self.register_parameter(name='scattering_wavelets', param=nn.Parameter(wavelets))
                # 加载当前参数下的滤波器
                phi, psi = self.load_filters()
                # 使用加载的 wavelets 更新 psi 滤波器
                self.psi = update_psi(self.J, self.psi, self.scattering_wavelets)
                # 将原始参数作为缓冲区注册
                for i in range(0, len(self.params_filters)):
                    self.register_buffer(name='scattering_params_'+str(i), tensor=self.params_filters[i])
            else:
                # 如果不是 pixelwise，将每个参数列表中的张量转换为 Parameter 并注册
                for i in range(0, len(self.params_filters)):
                    self.params_filters[i] = nn.Parameter(self.params_filters[i])
                    self.register_parameter(name='scattering_params_'+str(i), param=self.params_filters[i])
                # 将参数列表本身包装为 ParameterList，使其能被模型识别为参数
                self.params_filters = nn.ParameterList(self.params_filters)
        else:
            # 如果滤波器不可学习，将所有参数作为缓冲区注册 (不参与梯度更新)
            for i in range(0, len(self.params_filters)):
                self.register_buffer(name='scattering_params_'+str(i), tensor=self.params_filters[i])
            # 获取当前注册的缓冲区字典
            buffer_dict = dict(self.named_buffers())
            # 更新 self.params_filters 列表，使其指向已注册的缓冲区
            for i in range(0, len(self.params_filters)):
                self.params_filters[i] = buffer_dict['scattering_params_'+str(i)]


        # --- 将网格作为缓冲区注册 ---
        self.register_buffer(name='grid', tensor=grid)


        # --- 定义前向传播预钩子 (Forward Pre-Hook) ---
        # 该钩子在每次前向传播前执行，用于更新滤波器
        def updateFilters_hook(self, ip):
            """
            前向传播预钩子函数。
            如果使用可学习散射，在训练阶段或散射层训练阶段，
            更新滤波器以反映通过梯度下降获得的新参数值。
            """
            # 检查是否在训练模式下且滤波器是可学习的
            if (self.training or self.scatteringTrain) and self.learnable:
                # 加载当前参数下的滤波器
                _, psi = self.load_filters()
                if not self.pixelwise:
                    # 如果不是 pixelwise，使用参数重新计算 wavelets
                    wavelets = morlets(self.grid,
                                       self.scattering_params_0,
                                       self.scattering_params_1,
                                       self.scattering_params_2,
                                       self.scattering_params_3)
                else:
                    # 如果是 pixelwise，直接使用注册的 wavelets 参数
                    wavelets = self.scattering_wavelets

                # 使用新计算的 wavelets 更新 psi 滤波器
                self.psi = update_psi(self.J, psi, wavelets)
                # 重新注册更新后的滤波器 (可能涉及内存或其他设置)
                self.register_filters()
                # 更新散射层的训练状态标志
                self.scatteringTrain = self.training
        # 注册前向传播预钩子
        self.pre_hook = self.register_forward_pre_hook(updateFilters_hook)

        # --- 定义前向传播钩子 (Forward Hook) ---
        # 该钩子在前向传播后执行，用于处理输出
        def reshape_hook(self, x, S):
            """
            前向传播钩子函数。
            对前向传播的输出 S 进行重塑。
            """
            # 从输出 S 中选取最后 n_coefficients 个通道 (假设它们是所需的散射系数)
            S = S[:, :, -self.n_coefficients:, :, :]
            # 重塑 S 的形状，将通道维度合并
            # 原始形状: (batch, n_scattering_types, n_coefficients, H_out, W_out)
            # 目标形状: (batch, n_coefficients * n_scattering_types, H_out, W_out)
            S = S.reshape(S.size(0), self.n_coefficients * S.size(1), S.size(3), S.size(4))
            # 返回处理后的 S
            return S

        # 注册前向传播钩子
        self.register_forward_hook(reshape_hook)


    def set_parameterization(self):
        '''
        根据字符串设置散射网络的参数化方式。

        'canonical': 标准参数化，参数与小波的尺度、方向等直接相关。`pixelwise` 和 `equivariant` 设为 False。
        'pixelwise': 像素级参数化，wavelets 本身作为参数 (`pixelwise` 设为 True)。
        'equivariant': 等变参数化，可能涉及旋转等变性 (`equivariant` 设为 True)。
        '''
        if self.parameterization == 'canonical':
            self.pixelwise = False
            self.equivariant = False
        elif self.parameterization == 'pixelwise':
            self.pixelwise = True
            self.equivariant = False
        elif self.parameterization == 'equivariant':
            self.pixelwise = False
            self.equivariant = True
        else:
            # 如果参数化方式不合法，抛出异常
            raise InvalidParameterizationException(f"Invalid parameterization: {self.parameterization}")

class sn_MultiScatteringBase(Scattering2DMul):
    """A learnable Multi-batch scattering nn.module
    parameters:
        learnable -- should the filters be learnable parameters of this model
        J -- scale of scattering (maybe 2,3,4 for now)
        N -- height of the input image
        M -- width of the input image
    """

    def __str__(self):
        tempL = " L" if self.learnable else "NL"
        tempI = "TF" if self.initialization == 'Tight-Frame' else "R"
        return f"{tempI} {tempL}"

    def __init__(self, J, L, N, M, second_order, initialization, seed,
                 learnable=True, lr_orientation=0.1,
                 lr_scattering=0.1, monitor_filters=True,
                 filter_video=False, parameterization='canonical'):
  
        #super(sn_ScatteringBase, self).__init__(J=J, shape=(M, N))
        super(sn_MultiScatteringBase, self).__init__(J=J, L=L, shape=(M, N))

        self.second_order = second_order
        self.learnable = learnable
        self.initialization = initialization
        self.lr_scattering = lr_scattering
        self.lr_orientation = lr_orientation
        self.M_coefficient = self.M / (2 ** self.J)
        self.N_coefficient = self.N / (2 ** self.J)
        self.parameterization = parameterization
        self.scatteringTrain = True

        self.L = L

        if second_order:
            self.n_coefficients = L * L * J * (J - 1) // 2  
        else:
            self.n_coefficients = L * L * J * (J - 1) // 2 + 1 + L * J * 2 

        self.set_parameterization()

        if initialization == "Tight-Frame":
            self.params_filters = create_filters_params(J, L, learnable, self.equivariant)  # kymatio init
        elif initialization == "Random":
            self.params_filters = create_filters_params_random(J, L, learnable, self.equivariant)  # random init
        else:
            raise InvalidInitializationException

        shape = (self.M_padded, self.N_padded,)
        ranges = [torch.arange(-(s // 2), -(s // 2) + s, dtype=torch.float) for s in shape]
        grid = torch.stack(torch.meshgrid(*ranges), 0)

        self.psi, wavelets = update_wavelets_psi(J, L, self.psi, shape, self.params_filters, self.equivariant)
        self.filterNum = wavelets.shape[2]

        self.register_single_filter = types.MethodType(_register_single_filter, self)
        self.register_filters()
        if learnable:
            if self.pixelwise:
                self.register_parameter(name='scattering_wavelets',
                                        param=nn.Parameter(wavelets))
                phi, psi = self.load_filters()

                self.psi = update_psi(self.J, self.psi, self.scattering_wavelets)

                for i in range(0, len(self.params_filters)):
                    self.register_buffer(name='scattering_params_' + str(i), tensor=self.params_filters[i])
            else:
                for i in range(0, len(self.params_filters)):
                    self.params_filters[i] = nn.Parameter(self.params_filters[i])
                    self.register_parameter(name='scattering_params_' + str(i), param=self.params_filters[i])
                self.params_filters = nn.ParameterList(self.params_filters)
        else:
            for i in range(0, len(self.params_filters)):
                self.register_buffer(name='scattering_params_' + str(i), tensor=self.params_filters[i])
            buffer_dict = dict(self.named_buffers())

            for i in range(0, len(self.params_filters)):
                self.params_filters[i] = buffer_dict['scattering_params_' + str(i)]

        self.register_buffer(name='grid', tensor=grid)

        def updateFilters_hook(self, ip):
            """if were using learnable scattering, update the filters to reflect
            the new parameter values obtained from gradient descent"""
            if (self.training or self.scatteringTrain) and self.learnable:
                _, psi = self.load_filters()
                if not self.pixelwise:
                    wavelets = morlets(self.grid,
                                       self.scattering_params_0,
                                       self.scattering_params_1,
                                       self.scattering_params_2,
                                       self.scattering_params_3)
                else:
                    wavelets = self.scattering_wavelets

                self.psi = update_psi(self.J, psi, wavelets)
                self.register_filters()
                self.scatteringTrain = self.training

        self.pre_hook = self.register_forward_pre_hook(updateFilters_hook)


        def reshape_hook(self, x, S):
            S0 = S[0]
            S0 = S0.reshape(S0.size(0), S0.size(1)*S0.size(2), S0.size(3), S0.size(4))
            S1 = S[1]
            S1 = S1.reshape(S1.size(0), S1.size(1)*S1.size(2), S1.size(3), S1.size(4))
            S2 = S[2]
            S2 = S2.reshape(S2.size(0), S2.size(1)*S2.size(2), S2.size(3), S2.size(4))
            return S0, S1, S2

        self.register_forward_hook(reshape_hook)

    def set_parameterization(self):
        '''
        Set the parameterization of the scattering network
        '''
        if self.parameterization == 'canonical':
            self.pixelwise = False
            self.equivariant = False
        elif self.parameterization == 'pixelwise':
            self.pixelwise = True
            self.equivariant = False
        elif self.parameterization == 'equivariant':
            self.pixelwise = False
            self.equivariant = True
        else:
            raise InvalidParameterizationException
