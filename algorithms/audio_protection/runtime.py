"""在 CUDA 首次分配前固定运算设置。不同硬件和库版本仍可能产生舍入差异。"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.manual_seed(20261218)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
