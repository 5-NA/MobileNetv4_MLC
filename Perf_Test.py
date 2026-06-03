#Perf_Test.py:对不同动态链接库运行过程进行perf性能测试。

import os
import torch
import timm
import time
import numpy as np
import tvm
import scipy.io
import subprocess
import signal
from tvm.runtime import vm as vm_rt
from urllib.request import urlopen
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import Dataset, DataLoader

#配置文件
BASE_DIR = "/home/user/Project/MobileNet/ImageNet"
IMG_DIR = BASE_DIR
DEVKIT_DIR = os.path.join(BASE_DIR, "ILSVRC2012_devkit_t12")
WEIGHTS_PATH = "./mobilenetv4_conv_medium.e500_r224_in1k/model.safetensors"
SO_PATH = "./Final_mobilenetv4_conv_medium_compiled2.so"

#验证集标签文件路径
GT_FILE = os.path.join(DEVKIT_DIR, "data", "ILSVRC2012_validation_ground_truth.txt")

class ImageNetFlatDataset(Dataset):
    def __init__(self, img_dir, gt_file, devkit_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        
        with open(gt_file, 'r') as f:
            raw_labels = [int(line.strip()) for line in f.readlines()]
        
        self.label_map = self._get_id_to_idx_map(devkit_dir)
        self.labels = [self.label_map[id] for id in raw_labels]
        print(f"成功加载并校准标签，共 {len(self.labels)} 条记录")

    def _get_id_to_idx_map(self, devkit_dir):
        meta_path = os.path.join(devkit_dir, "data", "meta.mat")
        meta = scipy.io.loadmat(meta_path)
        synsets = meta['synsets']
        id_to_wnid = {int(s[0][0][0][0]): s[0][1][0] for s in synsets if int(s[0][0][0][0]) <= 1000}
        sorted_wnids = sorted(id_to_wnid.values())
        wnid_to_idx = {wnid: idx for idx, wnid in enumerate(sorted_wnids)}
        id_to_idx = {ils_id: wnid_to_idx[wnid] for ils_id, wnid in id_to_wnid.items()}
        return id_to_idx

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_name = f"ILSVRC2012_val_{idx + 1:08d}.JPEG"
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


# 测试函数 
def run_evaluation(model_type, dataloader, pytorch_model=None, tvm_vm=None, tvm_device=None, enable_perf=False):
    print(f"\n" + "="*50)
    print(f"🚀 开始执行实验: {model_type.upper()} 模型推理测试")
    print("="*50)
    
    top1_correct = 0
    top5_correct = 0
    total_samples = 0
    pure_inference_time = 0.0  
    
    perf_process = None

    # 动态挂载 perf 监听
    if enable_perf and model_type == "tvm":
        main_pid = os.getpid()
        print(f"\n[Perf 监控] 正在挂载 perf 到主进程 (PID: {main_pid})...")
        print("[Perf 监控] 提示：这会自动过滤掉 DataLoader 子进程的 I/O 干扰。")
        
        perf_path = "/home/user/linux/tools/perf/perf"

        # 组装 perf 命令
        perf_cmd = [
            "sudo",perf_path, "stat",
            "-e", "task-clock,cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses",
            "-p", str(main_pid)
        ]
        
        try:
            # 在后台启动 perf
            perf_process = subprocess.Popen(perf_cmd)
            time.sleep(1.5) # 给 perf 1.5 秒的时间完成内核绑定
            print("[Perf 监控] 挂载成功，正式开始推理！\n")
        except FileNotFoundError:
            print("[错误] 找不到 perf 工具，请确保已安装 linux-tools。")
            perf_process = None

    with torch.no_grad():
        for images, labels in dataloader:
            
            start_time = time.perf_counter()
            
            if model_type == "pytorch":
                outputs = pytorch_model(images)
            elif model_type == "tvm":
                tvm_out = tvm_vm["main"](images.numpy())
                outputs = torch.from_numpy(tvm_out.numpy())
                
            end_time = time.perf_counter()
            pure_inference_time += (end_time - start_time)
            
            _, top5_preds = outputs.topk(5, 1, True, True)
            top1_preds = top5_preds[:, 0]

            total_samples += labels.size(0)
            top1_correct += (top1_preds == labels).sum().item()
            top5_correct += (top5_preds == labels.view(-1, 1)).sum().item()

            if total_samples % 1000 == 0:
                current_fps = total_samples / pure_inference_time
                print(f"进度: {total_samples}/50000 | 当前 Top-1: {top1_correct/total_samples:.4f} | 纯推理 FPS: {current_fps:.2f}")


    if perf_process:
        print("\n[Perf 监控] 推理循环结束，正在向 perf 发送中断信号生成报告...")
        # 向 perf 子进程发送 SIGINT (相当于键盘按 Ctrl+C)，让它正常打印出统计报告
        perf_process.send_signal(signal.SIGINT)
        perf_process.wait() # 等待报告打印完毕
        print("[Perf 监控] 报告生成完毕！")

    avg_per_img = pure_inference_time / total_samples
    fps = 1 / avg_per_img

    print("\n" + "█"*50)
    print(f"【{model_type.upper()} 实验报告】")
    print(f"总处理图像数: {total_samples}")
    print(f"纯推理总耗时: {pure_inference_time:.2f} 秒 (排除数据加载 IO 开销)")
    print(f"平均每秒处理图像数 (FPS): {fps:.2f}")
    print(f"最终 Top-1 精度: {(top1_correct / total_samples)*100:.2f}%")
    print("█"*50 + "\n")
    
    return fps, (top1_correct / total_samples)*100


if __name__ == "__main__":
    print("输入数据batchsize=2的测试...")
    
    print("加载 PyTorch 原始模型...")
    pytorch_model = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
    state_dict = load_file(WEIGHTS_PATH)
    pytorch_model.load_state_dict(state_dict, strict=True)
    pytorch_model = pytorch_model.eval()

    data_config = timm.data.resolve_model_data_config(pytorch_model)
    transform = timm.data.create_transform(**data_config, is_training=False)

    print("加载 TVM 编译优化后的模型...")
    tvm_device = tvm.cpu(0)  
    try:
        ex = tvm.runtime.load_module(SO_PATH)
        tvm_vm = vm_rt.VirtualMachine(ex, tvm_device)
    except Exception as e:
        print(f"警告: 无法加载 TVM .so 文件。错误信息: {e}")
        tvm_vm = None
    
    dataset = ImageNetFlatDataset(IMG_DIR, GT_FILE, DEVKIT_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=2)

    print("--- 正在进行模型预热 (TVM) ---")
    input_size = data_config['input_size'] 
    dummy_input = torch.randn(2, *input_size)
    with torch.no_grad():
        for i in range(10):  
            if tvm_vm is not None:
                tvm_dummy = dummy_input.numpy()
                _ = tvm_vm["main"](tvm_dummy)
    print("--- 预热完成 ---")

    # 为了节省时间，直接跳过 PyTorch 的完整测试（或者你可以选择取消注释运行）
    # pytorch_fps, pytorch_top1 = run_evaluation("pytorch", dataloader, pytorch_model=pytorch_model)

    # 运行 TVM 测试，并开启 Perf 监控
    if tvm_vm is not None:
        tvm_fps, tvm_top1 = run_evaluation(
            model_type="tvm", 
            dataloader=dataloader, 
            tvm_vm=tvm_vm, 
            tvm_device=tvm_device,
            enable_perf=True  # <--- 在这里开启 Perf 监控
        )