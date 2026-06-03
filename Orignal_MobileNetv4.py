#Original_MobileNetv4.py:进行原始的MobileNetv4的性能测试。

import os
import torch
import timm
from safetensors.torch import load_file
from PIL import Image
import numpy as np
import time
import tvm
import profile
from tvm import relax
from torch.profiler import profile, record_function, ProfilerActivity

os.environ["TVM_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
torch.set_num_threads(1)

#配置文件与路径
IMAGE_PATH = "/home/user/Project/MobileNet/beignets-task-guide.png" 
WEIGHTS_PATH = "./mobilenetv4_conv_medium.e500_r224_in1k/model.safetensors"
#动态库路径
SO_PATH = "./Final_mobilenetv4_conv_medium_compiled.so"

# 循环测试次数
WARMUP_RUNS = 10
TEST_RUNS = 50

print("█" * 50)
print("开始 MobileNetV4 性能对比测试 (PyTorch vs TVM)")
print("█" * 50 + "\n")


# 加载与预处理图像
print("[1/4] 准备图像与预处理...")
#建一个临时模型用来拿 transform 配置
temp_model = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
data_config = timm.data.resolve_model_data_config(temp_model)
transform = timm.data.create_transform(**data_config, is_training=False)

# 读取图片并预处理
img = Image.open(IMAGE_PATH).convert("RGB")
# PyTorch 输入: [1, 3, 224, 224] 的 Tensor
pt_input = transform(img).unsqueeze(0) 
# TVM 输入: 绝对一致的 NumPy 数组
tvm_input_np = pt_input.numpy() 

print("图像预处理完毕！\n")


# 原始 PyTorch 模型测试
print(f"[2/4] 加载并测试 PyTorch 模型 (测试次数: {TEST_RUNS})...")
model_pt = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
model_pt.load_state_dict(load_file(WEIGHTS_PATH), strict=True)
model_pt.eval()

with torch.no_grad():
    # 预热
    for _ in range(WARMUP_RUNS):
        _ = model_pt(pt_input)
    
    # 正式测速
    start_time = time.perf_counter()
    for _ in range(TEST_RUNS):
        pt_output = model_pt(pt_input)
    pt_total_time = time.perf_counter() - start_time

pt_avg_time = pt_total_time / TEST_RUNS
pt_fps = 1.0 / pt_avg_time
print("PyTorch 测试完成！\n")

