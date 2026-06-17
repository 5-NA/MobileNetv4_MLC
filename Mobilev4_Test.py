#Mobilev4_Test.py:用于测试原始MobileNetv4与编译优化后的MobileNetv4两者的吞吐量、速度等。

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

#密码
SUDO_PASSWORD = "user"

#配置文件
BASE_DIR = "/home/user/Project/MobileNet/ImageNet"
IMG_DIR = BASE_DIR
DEVKIT_DIR = os.path.join(BASE_DIR, "ILSVRC2012_devkit_t12")
WEIGHTS_PATH = "./mobilenetv4_conv_medium.e500_r224_in1k/model.safetensors"
SO_PATH = "./Nonquantization/Dynamic_so/Final_mobilenetv4_conv_medium_compiled1.so"
#Perf路径
PERF_PATH = "/home/user/linux/tools/perf/perf"

#验证集标签文件路径
GT_FILE = os.path.join(DEVKIT_DIR, "data", "ILSVRC2012_validation_ground_truth.txt")

class ImageNetFlatDataset(Dataset):
    def __init__(self, img_dir, gt_file, devkit_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        
        #加载原始标签(1-1000)
        with open(gt_file, 'r') as f:
            raw_labels = [int(line.strip()) for line in f.readlines()]
        
        #将ILSVRC ID转换为字典序索引
        self.label_map = self._get_id_to_idx_map(devkit_dir)
        self.labels = [self.label_map[id] for id in raw_labels]
        
        print(f"成功加载并校准标签，共 {len(self.labels)} 条记录")


    #解析meta.mat文件，建立图片和标签的正确索引
    def _get_id_to_idx_map(self, devkit_dir):
        meta_path = os.path.join(devkit_dir, "data", "meta.mat")
        meta = scipy.io.loadmat(meta_path)
        synsets = meta['synsets']

        #提取前1000个分类的ID和对应的WNID，并建立映射关系
        id_to_wnid = {int(s[0][0][0][0]): s[0][1][0] for s in synsets if int(s[0][0][0][0]) <= 1000}
        sorted_wnids = sorted(id_to_wnid.values())
        wnid_to_idx = {wnid: idx for idx, wnid in enumerate(sorted_wnids)}

        #建立最终的ID到索引的映射关系
        id_to_idx = {ils_id: wnid_to_idx[wnid] for ils_id, wnid in id_to_wnid.items()}
        return id_to_idx


    def __len__(self):
        return len(self.labels)


    #按照ILSVRC标准命名规则拼接文件名
    def __getitem__(self, idx):
        img_name = f"ILSVRC2012_val_{idx + 1:08d}.JPEG"
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


#测试函数
def run_evaluation(model_type, dataloader, pytorch_model=None, tvm_vm=None, tvm_device=None):
    print(f"\n" + "="*50)
    print(f"🚀 开始执行实验: {model_type.upper()} 模型推理测试")
    print("="*50)
    
    top1_correct = 0
    top5_correct = 0
    total_samples = 0
    #只统计模型前向传播的时间，排除数据加载干扰
    pure_inference_time = 0.0  
    #记录含IO的总时间
    e2e_start_time=time.perf_counter()
    
    # #TVM预分配内存
    # if model_type == "tvm":
    #     input_shape = (1, 3, 224, 224)
    #     # 在CPU上预留输入坑位，避免循环内反复创建内存导致测速不准
    #     tvm_input_nd = tvm.nd.empty(input_shape, dtype="float32", device=tvm_device)
    
    #perf启动并挂载
    main_pid = os.getpid()
    perf_file_name = f"./Results/Pytorch_and_Tvm/Perf/perf_report_{model_type}_1.txt"
    perf_file = open(perf_file_name, "w")

    # 使用 sudo -S 让 sudo 从管道接受密码而不是卡在终端
    perf_cmd = [
        "sudo", "-S", PERF_PATH, "stat",
        "-e", "task-clock,cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses",
        "-p", str(main_pid)
    ]

    perf_process = None
    try:
        print(f"[Perf] 正在将 perf 挂载至当前主进程 (PID: {main_pid})...")
        # 开启 stdin 管道以输入密码
        perf_process = subprocess.Popen(perf_cmd, stdin=subprocess.PIPE,stdout=subprocess.DEVNULL, stderr=perf_file, text=True)
        # 自动输入密码并回车
        perf_process.stdin.write(f"{SUDO_PASSWORD}\n")
        perf_process.stdin.flush()

        time.sleep(1.5)
        print(f"[Perf] 挂载成功！硬件计数指标将输出至 {perf_file_name}\n")
    except Exception as e:
        print(f"[Perf] 挂载失败: {e}\n")
   
    with torch.no_grad():
        for images, labels in dataloader:
            images_np=images.numpy()
            #计时开始(只统计纯推理时间)
            start_time = time.perf_counter()
            
            try:
                if model_type == "pytorch":
                    outputs = pytorch_model(images)
            
                elif model_type == "tvm":
                    tvm_out = tvm_vm["main"](images_np)
                    #TVM NDArray 转回 PyTorch Tensor 以复用精度计算逻辑
                    outputs = torch.from_numpy(tvm_out.numpy())

            except Exception as e:
                print("推理出现问题!")
                
            #计时结束
            end_time = time.perf_counter()
            pure_inference_time += (end_time - start_time)
            
            #统计精度
            _, top5_preds = outputs.topk(5, 1, True, True)
            top1_preds = top5_preds[:, 0]

            total_samples += labels.size(0)
            
            top1_correct += (top1_preds == labels).sum().item()
            top5_correct += (top5_preds == labels.view(-1, 1)).sum().item()

            #打印进度与结果展示
            if total_samples % 1000 == 0:
                current_fps = total_samples / pure_inference_time
                print(f"\n进度: {total_samples}/50000 | 当前 Top-1: {top1_correct/total_samples:.4f} | 纯推理 FPS: {current_fps:.2f}")
                
                #打印当前图像比对情况
                pred_id = top1_preds[0].item()
                true_id = labels[0].item()
                match = "✓" if pred_id == true_id else "✗"
                print(f"  [最新图像] 预测分类 ID: {pred_id:<4} | 真实分类 ID: {true_id:<4} | 状态: {match}")
    
    #全局计时结束
    e2e_end_time = time.perf_counter()
    total_e2e_time = e2e_end_time - e2e_start_time
    e2e_fps = total_samples / total_e2e_time

    if perf_process:
        print(f"\n[Perf] 正在停止 {model_type.upper()} 模型的性能监控，生成最终报告...")
        try:
            # 组装一个带密码的 sudo kill 命令强制停止 perf
            kill_cmd = ["sudo", "-S", "pkill", "-SIGINT", str(perf_process.pid)]
            kill_proc = subprocess.Popen(kill_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            kill_proc.communicate(input=f"{SUDO_PASSWORD}\n")
            
            perf_process.wait(timeout=3)
        except Exception as e:
            print(f"[Perf] 停止时发生未知错误: {e}")
        finally:
            perf_file.close()
            print(f"✅ [Perf] 报告已成功保存至: {perf_file_name}")

    # 最终结果统计
    avg_per_img = pure_inference_time / total_samples
    pure_fps = 1 / avg_per_img

    print("\n" + "█"*50)
    print(f"【{model_type.upper()} 实验报告】")
    print(f"总处理图像数: {total_samples}")
    print(f"端到端总耗时 (含IO及打印): {total_e2e_time:.2f} 秒")
    print(f"端到端 FPS (含IO): {e2e_fps:.2f}")
    print(f"纯推理总耗时: {pure_inference_time:.2f} 秒 (排除数据加载 IO 开销)")
    print(f"平均每张图像推理时间: {avg_per_img:.4f} 秒")
    print(f"平均每秒处理图像数 (FPS): {pure_fps:.2f}")
    print(f"最终 Top-1 精度: {(top1_correct / total_samples)*100:.2f}%")
    print(f"最终 Top-5 精度: {(top5_correct / total_samples)*100:.2f}%")
    print("█"*50 + "\n")
    
    return pure_fps,e2e_fps, (top1_correct / total_samples)*100


#主函数
if __name__ == "__main__":
    print("输入数据batchsize=1的测试...")
    print("加载 PyTorch 原始模型...")
    pytorch_model = timm.create_model(
        "mobilenetv4_conv_medium.e500_r224_in1k",
        pretrained=False
    )
    state_dict = load_file(WEIGHTS_PATH)
    pytorch_model.load_state_dict(state_dict, strict=True)
    pytorch_model = pytorch_model.eval()

    # #模型预处理
    data_config = timm.data.resolve_model_data_config(pytorch_model)
    transform = timm.data.create_transform(**data_config, is_training=False)

    print("加载 TVM 编译优化后的模型...")
    #指定飞腾派CPU
    tvm_device = tvm.cpu(0)  
    try:
        ex = tvm.runtime.load_module(SO_PATH)
        tvm_vm = vm_rt.VirtualMachine(ex, tvm_device)
    except Exception as e:
        print(f"警告: 无法加载 TVM .so 文件，请确保 SO_PATH 路径正确。错误信息: {e}")
        tvm_vm = None
    

    #数据加载
    dataset = ImageNetFlatDataset(IMG_DIR, GT_FILE, DEVKIT_DIR, transform=transform)
    #控制batch_size=1
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2,drop_last=True)

    #预热
    print("--- 正在进行模型预热 (PyTorch & TVM) ---")
    input_size = data_config['input_size'] 
    warmup_batch_size = 1
    dummy_input = torch.randn(warmup_batch_size, *input_size)

    with torch.no_grad():
        for i in range(10):  
            # _ = pytorch_model(dummy_input)
            if tvm_vm is not None:
                tvm_dummy = dummy_input.numpy()
                _ = tvm_vm["main"](tvm_dummy)
    print("--- 预热完成 ---")

    #Baseline (PyTorch)
    pytorch_pure_fps,pytorch_e2e_fps, pytorch_top1 = run_evaluation(
        model_type="pytorch", 
        dataloader=dataloader, 
        pytorch_model=pytorch_model
    )

    #Optimized (TVM)
    if tvm_vm is not None:
        tvm_pure_fps,tvm_e2e_fps,tvm_top1 = run_evaluation(
            model_type="tvm", 
            dataloader=dataloader, 
            tvm_vm=tvm_vm, 
            tvm_device=tvm_device
        )
        
        #最终对比总结
        print("🏆 最终对标总结 🏆")
        print(f"PyTorch 纯算力 FPS : {pytorch_pure_fps:.2f}  | 端到端 FPS : {pytorch_e2e_fps:.2f}")
        print(f"TVM     纯算力 FPS : {tvm_pure_fps:.2f}  | 端到端 FPS : {tvm_e2e_fps:.2f}")
        print(f"✨ 纯算力提升倍数    : {tvm_pure_fps / pytorch_pure_fps:.2f}x")
        print(f"✨ 端到端提升倍数    : {tvm_e2e_fps / pytorch_e2e_fps:.2f}x")
        print(f"精度损失 (Top-1)    : {abs(pytorch_top1 - tvm_top1):.4f}% (应极小或无损)")

