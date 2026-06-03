#Optimized_MobileNetv4.py:进行编译优化后的MobileNetv4的性能测试。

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

#编译后 TVM (.so) 模型测试
print(f"[3/4] 加载并测试 TVM (.so) 模型 (测试次数: {TEST_RUNS})...")
# 飞腾派使用 ARM CPU，所以这里是 cpu(0)
dev = tvm.cpu(0) 
ex = tvm.runtime.load_module(SO_PATH)
vm = relax.VirtualMachine(ex, dev)


# 寻找入口函数，默认是 "main"
# 预热
for _ in range(WARMUP_RUNS):
    _ = vm["main"](tvm_input_np)

# 正式测速
start_time = time.perf_counter()
for _ in range(TEST_RUNS):
    tvm_output = vm["main"](tvm_input_np)
tvm_total_time = time.perf_counter() - start_time

tvm_avg_time = tvm_total_time / TEST_RUNS
tvm_fps = 1.0 / tvm_avg_time
print("TVM 测试完成！\n")