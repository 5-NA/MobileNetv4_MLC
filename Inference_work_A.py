import os
import time
import multiprocessing as mp
import subprocess
import signal
import numpy as np
import torch
import timm
import scipy.io
from PIL import Image
from torch.utils.data import Dataset,DataLoader,Subset

# 0, 1 是小核 (FTC310), 2, 3 是大核 (FTC664)
CORE_LITTLE = {0, 1}
CORE_BIG = {2, 3}
MODEL_PATH="./Nonquantization/Dynamic_so/Final_mobilenetv4_conv_medium_compiled8.so"

#测试数据路径
BASE_DIR = "/home/user/Project/MobileNet/ImageNet"
IMG_DIR = BASE_DIR
DEVKIT_DIR = os.path.join(BASE_DIR, "ILSVRC2012_devkit_t12")
GT_FILE = os.path.join(DEVKIT_DIR, "data", "ILSVRC2012_validation_ground_truth.txt")

#ImageNet数据类，用于加载ImageNet数据并进行处理
class ImageNetFlatDataset(Dataset):
    def __init__(self, img_dir, gt_file, devkit_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        
        with open(gt_file, 'r') as f:
            raw_labels = [int(line.strip()) for line in f.readlines()]
        
        self.label_map = self._get_id_to_idx_map(devkit_dir)
        self.labels = [self.label_map[id] for id in raw_labels]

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


#用于监视CPU核利用率,这里是每隔2s打印一次CPU利用率
def cpu_monitor_worker(interval, stop_event):
    try:
        import psutil
    except ImportError:
        print("[CPU 监控] ❌ 缺少 psutil 库，请先执行: pip install psutil")
        return

    print(f"\n[CPU 监控] 📊 开始后台记录 CPU 核心利用率 (每 {interval} 秒刷新)...")
    
    # 第一次调用 cpu_percent
    psutil.cpu_percent(interval=None, percpu=True)

    # 循环监控，直到主进程发出停止信号
    while not stop_event.is_set():
        time.sleep(interval)
        # 获取每个核心的利用率百分比
        usage = psutil.cpu_percent(interval=None, percpu=True)
        
        # 飞腾派有 4 个核心，0,1为小核，2,3为大核
        if len(usage) >= 4:
            little_str = f"小核(0): {usage[0]:>5.1f}%, 小核(1): {usage[1]:>5.1f}%"
            big_str    = f"大核(2): {usage[2]:>5.1f}%, 大核(3): {usage[3]:>5.1f}%"
            print(f"[CPU 监控] {little_str}  |  {big_str}")


#推理函数
def inference_worker(worker_name, core_ids, so_path, task_queue, result_queue):
    """
    独立的推理子进程：绑定特定的核心，挂载 perf 监听，独立运行。
    """
    # 强制将当前进程绑定到指定的物理核心上
    os.sched_setaffinity(0, core_ids)
    
    # 限制当前进程的 TVM 线程数，防止跨核抢占
    os.environ["TVM_NUM_THREADS"] = str(len(core_ids))
    os.environ["OMP_NUM_THREADS"] = str(len(core_ids))

    #禁用TVM底层C++的自动绑核逻辑
    os.environ["TVM_BIND_THREADS"]="0"

    import tvm
    from tvm.runtime import vm as vm_rt

    main_pid = os.getpid()
    print(f"[{worker_name}] 启动！PID: {main_pid} | 绑定核心: {core_ids} | 准备抢单！")


    #数据加载
    dummy_model = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
    data_config = timm.data.resolve_model_data_config(dummy_model)
    data_config['input_size'] = (3, 224, 224)
    transform = timm.data.create_transform(**data_config, is_training=False)
    
    dataset = ImageNetFlatDataset(IMG_DIR, GT_FILE, DEVKIT_DIR, transform=transform)

    # 加载编译好的动态链接库
    tvm_device = tvm.cpu(0)
    try:
        ex = tvm.runtime.load_module(so_path)
        tvm_vm = vm_rt.VirtualMachine(ex, tvm_device)
    except Exception as e:
        print(f"[{worker_name}] 无法加载模型: {e}")
        return


    # 预热，使用第一个batchsize做预热
    dummy_input_np=np.random.randn(8,3,224,224).astype("float32")
    for _ in range(10):
        _ = tvm_vm["main"](dummy_input_np)


    # 正式性能测试
    pure_inference_time = 0.0
    top1_correct = 0
    top5_correct = 0
    total_processed = 0

    #用于记录A板的端到端时间
    worker_wall_start=time.perf_counter()
    
    while True:
        #从队列抢夺一个任务包
        chunk = task_queue.get()
        
        # 判断队列是否为空
        if chunk is None:
            print(f"[{worker_name}] 收到下班信号，总计处理了 {total_processed} 张图。")
            break
            
        start_idx, end_idx = chunk
        
        #动态切分子集并创建 DataLoader
        subset = Subset(dataset, range(start_idx, end_idx))
        dataloader = DataLoader(subset, batch_size=8, shuffle=False, num_workers=0,drop_last=True)
        
        #执行这一个Chunk的纯推理
        for images, labels in dataloader:
            img_np=images.numpy()
            start_time = time.perf_counter()
            try:
                tvm_out = tvm_vm["main"](img_np)
            except Exception as e:
                print("推理出现了问题")
            end_time = time.perf_counter()
            
            pure_inference_time += (end_time - start_time)
            
            outputs = torch.from_numpy(tvm_out.numpy())
            _, top5_preds = outputs.topk(5, 1, True, True)
            top1_preds = top5_preds[:, 0]
            
            top1_correct += (top1_preds == labels).sum().item()
            top5_correct += (top5_preds == labels.view(-1, 1)).sum().item()
            
            total_processed += labels.size(0)
            
            if total_processed % 100 == 0:
                print(f"[{worker_name}] 进度: 已抢单并处理 {total_processed} 张图")

    worker_wall_end=time.perf_counter()
    worker_wall_time=worker_wall_end-worker_wall_start


    # 计算最终的吞吐量和精度
    if total_processed > 0:
        fps = total_processed / pure_inference_time
        accuracy = (top1_correct / total_processed) * 100
        top5_accuracy = (top5_correct / total_processed) * 100
    else:
        fps = accuracy = top5_accuracy = 0.0

            
    print(f"✅ [{worker_name}] 完成! 纯耗时: {pure_inference_time:.2f}s | 独立 FPS: {fps:.2f} | Top-1: {accuracy:.2f}% | Top-5: {top5_accuracy:.2f}%")

    if result_queue is not None:
        result_queue.put({
            "name": worker_name,
            "time": pure_inference_time,
            #这里的wall_time只记录了A板的大核（针对异构平台想法）
            "wall_time":worker_wall_time,
            "fps": fps,
            "accuracy": accuracy,
            "top5_accuracy": top5_accuracy,
            "top5_correct": top5_correct,
            "correct": top1_correct,
            #记录该进程实际抢到了多少张
            "total": total_processed  
        })

