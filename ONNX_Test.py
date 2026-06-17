import os
import torch
import timm
import time
import numpy as np
import scipy.io
import onnxruntime as ort
from urllib.request import urlopen
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# 配置文件
BASE_DIR = "/home/user/Project/MobileNet/ImageNet"
IMG_DIR = BASE_DIR
DEVKIT_DIR = os.path.join(BASE_DIR, "ILSVRC2012_devkit_t12")
# 指定你的 ONNX 模型路径
ONNX_MODEL_PATH = "./Nonquantization/IR/mobilenetv4_conv_medium4.onnx" 

# 验证集标签文件路径
GT_FILE = os.path.join(DEVKIT_DIR, "data", "ILSVRC2012_validation_ground_truth.txt")

class ImageNetFlatDataset(Dataset):
    def __init__(self, img_dir, gt_file, devkit_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        # 加载原始标签(1-1000)
        with open(gt_file, 'r') as f:
            raw_labels = [int(line.strip()) for line in f.readlines()]

        # 将ILSVRC ID转换为字典序索引
        self.label_map = self._get_id_to_idx_map(devkit_dir)
        self.labels = [self.label_map[id] for id in raw_labels]

        print(f"成功加载并校准标签，共 {len(self.labels)} 条记录")

    # 解析meta.mat文件，建立图片和标签的正确索引
    def _get_id_to_idx_map(self, devkit_dir):
        meta_path = os.path.join(devkit_dir, "data", "meta.mat")
        meta = scipy.io.loadmat(meta_path)
        synsets = meta['synsets']

        # 提取前1000个分类的ID和对应的WNID，并建立映射关系
        id_to_wnid = {int(s[0][0][0][0]): s[0][1][0] for s in synsets if int(s[0][0][0][0]) <= 1000}
        sorted_wnids = sorted(id_to_wnid.values())
        wnid_to_idx = {wnid: idx for idx, wnid in enumerate(sorted_wnids)}

        # 建立最终的ID到索引的映射关系
        id_to_idx = {ils_id: wnid_to_idx[wnid] for ils_id, wnid in id_to_wnid.items()}
        return id_to_idx

    def __len__(self):
        return len(self.labels)

    # 按照ILSVRC标准命名规则拼接文件名
    def __getitem__(self, idx):
        img_name = f"ILSVRC2012_val_{idx + 1:08d}.JPEG"
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


# 测试函数
def run_evaluation(dataloader, ort_session):
    print(f"\n" + "="*50)
    print(f"🚀 开始执行实验: ONNX RUNTIME 基线模型推理测试")
    print("="*50)

    top1_correct = 0
    top5_correct = 0
    total_samples = 0
    # 只统计模型前向传播的时间，排除数据加载干扰
    pure_inference_time = 0.0

    # 获取 ONNX 模型的输入输出节点名称
    input_name = ort_session.get_inputs()[0].name
    output_name = ort_session.get_outputs()[0].name

    #记录含IO的耗时
    global_start_time=time.perf_counter()

    with torch.no_grad():
        for images, labels in dataloader:
            images_np = images.numpy()

            # 计时开始(只统计纯推理时间)
            start_time = time.perf_counter()
            try:
                # 执行 ONNX Runtime 推理
                ort_outs = ort_session.run([output_name], {input_name: images_np})
                # 将输出转回 PyTorch Tensor 以复用精度计算逻辑
                outputs = torch.from_numpy(ort_outs[0])
            except Exception as e:
                print(f"推理出错! {e}")
                continue
                
            # 计时结束
            end_time = time.perf_counter()
            pure_inference_time += (end_time - start_time)

            # 统计精度
            _, top5_preds = outputs.topk(5, 1, True, True)
            top1_preds = top5_preds[:, 0]

            total_samples += labels.size(0)

            top1_correct += (top1_preds == labels).sum().item()
            top5_correct += (top5_preds == labels.view(-1, 1)).sum().item()

            # 打印进度与结果展示
            if total_samples % 1000 == 0:
                current_fps = total_samples / pure_inference_time
                print(f"\n进度: {total_samples}/50000 | 当前 Top-1: {top1_correct/total_samples:.4f} | 纯推理 FPS: {current_fps:.2f}")

                # 打印当前图像比对情况
                pred_id = top1_preds[0].item()
                true_id = labels[0].item()
                match = "✓" if pred_id == true_id else "✗"
                print(f"  [最新图像] 预测分类 ID: {pred_id:<4} | 真实分类 ID: {true_id:<4} | 状态: {match}")

    #端到端计时结束
    global_end_time=time.perf_counter()
    total_wall_time=global_end_time-global_start_time

    # 最终结果统计
    avg_per_img = pure_inference_time / total_samples
    pure_fps = 1 / avg_per_img
    end_to_end_fps=total_samples/total_wall_time

    print("\n" + "█"*50)
    print(f"【ONNX RUNTIME 基线 实验报告】")
    print(f"总处理图像数: {total_samples}")
    print(f"包含数据加载的系统总耗时: {total_wall_time:.2f} 秒")
    print(f" 端到端 FPS (含IO): {end_to_end_fps:.2f}")
    print(f"纯推理总耗时: {pure_inference_time:.2f} 秒 (排除数据加载 IO 开销)")
    print(f"平均每张图像推理时间: {avg_per_img:.4f} 秒")
    print(f"平均每秒处理图像数 (FPS): {pure_fps:.2f}")
    print(f"最终 Top-1 精度: {(top1_correct / total_samples)*100:.2f}%")
    print(f"最终 Top-5 精度: {(top5_correct / total_samples)*100:.2f}%")
    print("█"*50 + "\n")

    return pure_fps,end_to_end_fps,(top1_correct / total_samples)*100


# 主函数
if __name__ == "__main__":
    print("输入数据batchsize=4的测试...")
    
    # 为了保证数据预处理完全一致，依然通过 timm 获取原本的 data_config
    print("解析数据预处理配置...")
    dummy_model = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
    data_config = timm.data.resolve_model_data_config(dummy_model)
    transform = timm.data.create_transform(**data_config, is_training=False)

    print(f"加载 ONNX Runtime 基线模型: {ONNX_MODEL_PATH} ...")
    try:
        # 使用默认的配置，不指定线程，不添加优化选项，只使用 CPU 模式
        providers = ['CPUExecutionProvider']
        ort_session = ort.InferenceSession(ONNX_MODEL_PATH, providers=providers)
    except Exception as e:
        print(f"警告: 无法加载 ONNX 文件，请确保路径正确。错误信息: {e}")
        exit(1)

    # 数据加载
    dataset = ImageNetFlatDataset(IMG_DIR, GT_FILE, DEVKIT_DIR, transform=transform)
    # 控制 batch_size=1
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=2, drop_last=True)

    # 预热
    print("--- 正在进行模型预热 (ONNX Runtime) ---")
    input_size = data_config['input_size']
    warmup_batch_size = 4
    dummy_input = np.random.randn(warmup_batch_size, *input_size).astype(np.float32)
    
    input_name = ort_session.get_inputs()[0].name
    for i in range(10):
        _ = ort_session.run(None, {input_name: dummy_input})
    print("--- 预热完成 ---")

    # 执行测试
    onnx_pure_fps, onnx_end_to_end_fps,onnx_top1 = run_evaluation(dataloader=dataloader, ort_session=ort_session)
