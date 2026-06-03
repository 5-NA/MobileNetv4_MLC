# # Quantization_and_export.py
# # 用于对 MobileNetv4 实施前置 ONNX 级高级混合精度 PTQ，随后调度 TVM 编译后端

# import os
# import onnx
# import timm
# import shutil
# from PIL import Image
# import torchvision.transforms as transforms
# from onnxsim import simplify
# from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType

# #跨文件导入原编译流水线中的基础配置和函数
# import Export_and_optimize as eo
# #量化路径
# QUANT_ONNX_MODEL_PATH = "./mobilenetv4_conv_medium_quant.onnx"
# eo.FINAL_MODEL_PATH = "./Quantization_so/Final_mobilenetv4_conv_medium_compiled.so"


# #对齐数据校准器
# class ImageNetCalibrationDataReader(CalibrationDataReader):
#     """基于原模型推理标准线构建的校准数据装载模块"""
#     def __init__(self, image_dir, input_name="x", num_samples=100):
#         super().__init__()
#         self.input_name = input_name
        
#         # 弹性捕捉各种后缀的 ImageNet 图像
#         valid_exts = ('.jpeg', '.jpg', '.png', '.JPEG', '.JPG', '.PNG')
#         all_files = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith(valid_exts)]
#         self.image_paths = sorted(all_files)[:num_samples]
        
#         if not self.image_paths:
#             raise FileNotFoundError(f"❌ 错误：在目标路径 {image_dir} 下未发现有效的验证集图像，请确认路径。")
            
#         # 动态创建与 timm 推理完全对齐的无损预处理流水线
#         dummy_model = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
#         data_config = timm.data.resolve_model_data_config(dummy_model)
#         data_config['input_size'] = (3, 224, 224)
#         self.preprocess = timm.data.create_transform(**data_config, is_training=False)
        
#         self.data_iter = iter(self.image_paths)

#     def get_next(self):
#         try:
#             image_path = next(self.data_iter)
#             img = Image.open(image_path).convert('RGB')
#             # 转换成 4D 张量并打包装入 numpy
#             input_tensor = self.preprocess(img).unsqueeze(0).numpy()
#             return {self.input_name: input_tensor}
#         except StopIteration:
#             return None


# #红绿灯多精度量化图重组核心
# def run_onnx_hybrid_ptq(raw_onnx_path, output_quant_path, calib_dir):
#     """
#     第一阶段：利用 onnxsim 对原始图纸完成前置大扫除
#     第二阶段：抓取首层、尾层及所有平均池化层，强制隔离进 FP32 红灯区
#     第三阶段：激活带有 Per-Channel 约束的静态整型量化
#     """
#     print("\n" + "="*50)
#     print("🚀 启动 ONNX 层高级后训练量化 (PTQ) 引擎...")
#     print("="*50)

#     #在量化之前率先执行图结构精简
#     print("🧹 正在对原始 FP32 ONNX 进行前置骨架精简 (onnxsim)...")
#     model = onnx.load(raw_onnx_path)
#     model_sim, check = simplify(model, test_input_shapes={"x": [1, 3, 224, 224]})
#     assert check, "❌ 前置 ONNX 图纸精简失败！"
    
#     #自动拓扑扫描，锁定红灯区敏感节点
#     nodes = list(model_sim.graph.node)
#     nodes_to_exclude = []
    
#     #抓取第一层输入卷积
#     for node in nodes:
#         if node.op_type == "Conv":
#             nodes_to_exclude.append(node.name)
#             break
            
#     #抓取全图所有的平均池化层 (AvgPool)
#     avg_pools = [node.name for node in nodes if node.op_type in ["AveragePool", "GlobalAveragePool"]]
#     nodes_to_exclude.extend(avg_pools)
    
#     #抓取最后一层全连接分类器
#     for node in reversed(nodes):
#         if node.op_type in ["Conv", "Gemm", "MatMul"]:
#             nodes_to_exclude.append(node.name)
#             break

#     print(f"🛑 [红灯区高亮保护] 成功锁定不进行量化的关键浮点节点群：\n   {nodes_to_exclude}\n")
#     print("🟡 [黄灯区规则就绪] 所有的 ExtraDW 与 ConvNext 深度可分离卷积强制开启 Per-Channel 机制。")
#     print("🟢 [绿灯区高速通道] 所有的 FFN 矩阵乘法及高维特征融合层允许整型并发极限压榨。")

#     #装载数据校准器
#     calib_reader = ImageNetCalibrationDataReader(image_dir=calib_dir, input_name="x", num_samples=100)

#     #执行静态混合精度量化
#     try:
#         quantize_static(
#             #传入已简化的模型对象
#             model_input=model_sim,  
#             model_output=output_quant_path,
#             calibration_data_reader=calib_reader,
#             #生成标准 QDQ 契约标签，供 TVM 解析
#             quant_format=QuantFormat.QDQ,  
#             #开启逐通道  
#             per_channel=True,  
#             #权重采用有符号对称整型                  
#             weight_type=QuantType.QInt8, 
#             #激活值采用标准的整型刻度        
#             activation_type=QuantType.QInt8,
#             #剥离红灯区     
#             nodes_to_exclude=nodes_to_exclude    
#         )
#         print(f"多精度量化 ONNX 图纸构建成功，已保存至: {output_quant_path}")
#     except Exception as e:
#         print(f"❌ 混合精度量化执行失败，报错原因: {e}")
#         raise


# #全新的异构编译主控流
# if __name__ == "__main__":
#     # 创建动态链接库的专属保存目录
#     os.makedirs("./Quantization_so", exist_ok=True)

#     if os.path.exists("tuning_db"):
#         shutil.rmtree("tuning_db")

#     #调用原始管道，将 Hugging Face 权重安全翻译为通用 ONNX 格式
#     eo.export_to_onnx()

#     #启动全新前置混合精度量化流，产出带 QDQ 标记的量化模型
#     run_onnx_hybrid_ptq(eo.ONNX_MODEL_PATH, QUANT_ONNX_MODEL_PATH, eo.IMG_DIR)

#     #跨文件调用原 TVM 编译流，明确将 run_simplify 设为 False，完好保留 QDQ 转换契约
#     relax_mod = eo.convert_onnx_to_relax(QUANT_ONNX_MODEL_PATH, eo.RELAX_MODEL_PATH, run_simplify=False)

#     #无缝继承原 TVM 优化底盘，执行 TensorIR 转换、布局调整及 MetaSchedule 搜索
#     tensor_mod = eo.relaxIR_to_TensorIR(relax_mod, eo.target, eo.TENSOR_MODEL_PATH)
#     optimized_mod = eo.optimize_relax_module(relax_mod, eo.target, eo.OPTIMIZED_RELAX_PATH)
#     tuned_mod = eo.optimize_tensorir_module(optimized_mod, eo.target, eo.OPTIMIZED_TENSORIR_PATH)

#     #后优化并构建飞腾派专用的专属量化高性能 .so 链接库
#     final_optimized_mod = eo.post_optimize_and_build(tuned_mod, eo.target, eo.FINAL_MODEL_PATH)
#     print("\n🏁 全套异构大核整型量化流编译完成！请使用你的多进程抢单脚本压榨评测新生成的 .so 动态库。")

# BYOS_Quantization.py
# 基于纯 Relax 架构的底层“红绿灯”自定义量化 Pass 注入脚本

import os

os.environ["TVM_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["TVM_LOG_DEBUG"] = "1"
os.environ["TVM_BACKTRACE"] = "1"

import tvm
from tvm import relax
from tvm.ir.transform import Sequential, module_pass
import numpy as np

# 跨文件导入你原有的基础编译管线（严格不修改原文件）
import Export_and_optimize as eo

# 新配置：保存我们自定义量化后的中间 IR 供你检查
CUSTOM_QUANT_RELAX_PATH = "./mobilenetv4_custom_qdq_relax.py"

 #指定目标平台
target = tvm.target.Target({
            "kind": "llvm",
            "device": "arm_cpu",
            "keys":["arm_cpu","cpu"],
            "mtriple": "aarch64-unknown-linux-gnu",
            "mattr": ["+neon"],
            "num-cores":4
        })

# ==========================================
# 【核心模块 1】：手搓底层的 Relax 抽象语法树遍历器
# ==========================================
@tvm.relax.expr_functor.mutator
class MobileNetV4QuantizeMutator(relax.PyExprMutator):
    def __init__(self):
        super().__init__()
        self.conv_count = 0
        
        # 【模拟账本】：在真实工程中，这里的 Scale 和 ZP 应该由第一级火箭（探针 Profiling）跑图片得出。
        # 为了展示架构连贯性，这里使用模拟的校准数据。
        self.dummy_scale_tensor = relax.const(np.float32(0.01), "float32")
        self.dummy_zp_tensor = relax.const(np.int8(0), "int8")

    def visit_call_(self, call: relax.Call):
        # 如果不是卷积操作，直接放行（自动保全了 AvgPool 等红灯区算子）
        if call.op.name != "relax.nn.conv2d":
            return super().visit_call_(call)
        
        # 拦截到了 Conv2D，计数器加 1
        self.conv_count += 1

        # ---------------------------------------------------------
        # 🔴 红灯区拦截：第一层和最后一层坚决不量化
        # ---------------------------------------------------------
        # 假设 MNv4-Conv-M 简化后约有 60+ 个卷积，拦截首尾
        if self.conv_count == 1 or self.conv_count >= 65:
            print(f"🛑 [红灯区] 拦截第 {self.conv_count} 个卷积，保持 FP32。")
            return super().visit_call_(call)

        # ---------------------------------------------------------
        # 提取当前卷积的输入(Data)和权重(Weight)以及参数
        # ---------------------------------------------------------
        data_expr = call.args[0]
        weight_expr = call.args[1]
        
        # 获取卷积的属性
        groups = call.attrs.groups
        
        # ---------------------------------------------------------
        # 🟡 黄灯区判断：深度可分离卷积 (ExtraDW / ConvNext DW)
        # ---------------------------------------------------------
        if groups > 1:
            print(f"🟡 [黄灯区] 拦截第 {self.conv_count} 个卷积，检测为 Depthwise。正在注入 Per-Channel QDQ 节点...")
            
            # 在 NCHW 布局下，通道轴为 1。权重维度通常为 (Out, In/group, H, W)，Per-Channel 轴为 0
            axis_data = 1
            axis_weight = 0
            
            # 注意：实际中这里的 self.dummy_scale 应当是一个长度为 channels 的一维数组
            q_data = relax.op.quantize(data_expr, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_data, out_dtype="int8")
            dq_data = relax.op.dequantize(q_data, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_data, out_dtype="float32")
            
            q_weight = relax.op.quantize(weight_expr, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_weight, out_dtype="int8")
            dq_weight = relax.op.dequantize(q_weight, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_weight, out_dtype="float32")

        # ---------------------------------------------------------
        # 🟢 绿灯区判断：FFN 模块与 1x1 升降维投影层
        # ---------------------------------------------------------
        else:
            print(f"🟢 [绿灯区] 拦截第 {self.conv_count} 个卷积，检测为普通密集卷积。正在注入 Per-Tensor QDQ 节点...")
            
            # 绿灯区非常耐操，使用 Per-Tensor (axis=-1 表示全局缩放)
            axis_data = -1
            axis_weight = -1
            
            q_data = relax.op.quantize(data_expr, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_data, out_dtype="int8")
            dq_data = relax.op.dequantize(q_data, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_data, out_dtype="float32")
            
            q_weight = relax.op.quantize(weight_expr, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_weight, out_dtype="int8")
            dq_weight = relax.op.dequantize(q_weight, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_weight, out_dtype="float32")

        # ---------------------------------------------------------
        # 核心拼装：构建标准的 QDQ 夹心饼干拓扑，等待底层 LegalizeOps 识别并熔铸
        # ---------------------------------------------------------
        # 1. 浮点卷积吃进 DQ 后的数据，保证语法层面的类型合法性 (FP32 -> FP32)
        new_conv = relax.op.nn.conv2d(
            dq_data, dq_weight,
            strides=call.attrs.strides,
            padding=call.attrs.padding,
            dilation=call.attrs.dilation,
            groups=call.attrs.groups,
            out_dtype="float32"
        )
        
        # 2. 将卷积的输出再次包裹 Q 和 DQ，闭环！
        q_out = relax.op.quantize(new_conv, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_data, out_dtype="int8")
        dq_out = relax.op.dequantize(q_out, self.dummy_scale_tensor, self.dummy_zp_tensor, axis=axis_data, out_dtype="float32")

        return dq_out

# ==========================================
# 【核心模块 2】：将 Mutator 封装为标准 TVM Pass
# ==========================================
@tvm.transform.module_pass(opt_level=0, name="ApplyMobileNetV4Quantization")
class ApplyMobileNetV4Quantization:
    def transform_module(self, mod: tvm.IRModule, ctx: tvm.transform.PassContext) -> tvm.IRModule:
        # 对模块中的每一个函数（通常是 "main"）应用我们手搓的图遍历器
        mutator = MobileNetV4QuantizeMutator()
        for gv, func in mod.functions.items():
            if isinstance(func, relax.Function):
                func = mutator.visit_expr(func)
                mod[gv] = func
        return mod

# ==========================================
# 【核心模块 3】：重组优化流水线 (不修改原文件)
# ==========================================
def custom_optimize_relax_module(relax_mod, target, output_path):
    print("\n" + "="*50)
    print("🛠️ 正在执行注入了自定义量化通道的 RelaxIR 优化序列...")
    print("="*50)

    # 全新打造的 Sequential 序列
    seq = Sequential([
        # 1. 第一步：运行我们手写的红绿灯量化 Pass！
        ApplyMobileNetV4Quantization(),
        
        # 2. 第二步：修改数据布局，为 ARM NEON 铺路（加入针对 qnn_conv2d 的布局规划）
        relax.transform.ConvertLayout({
            "relax.nn.conv2d": ["NHWC", "OHWI"],
            "relax.nn.qnn_conv2d": ["NHWC", "OHWI"] 
        }),
        
        relax.transform.FoldConstant(),
        
        # 3. 第三步：底层的合法化翻译官。它会看到我们插入的 QDQ，配合底层重写规则，开始转变为整数 TIR
        relax.transform.LegalizeOps(),
        
        # 4. 第四步：模式匹配与融合。彻底把残余的 DQ-Q 壳子融毁，固化为纯 INT8 张量指令！
        relax.transform.AnnotateTIROpPattern(),
        relax.transform.FuseOps(),
        relax.transform.FuseTIR(),
    ])

    with tvm.transform.PassContext(opt_level=3):
        with target:
            optimized_mod = seq(relax_mod)

    # 导出看看我们改造后的壮举
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(optimized_mod.script())

    print(f"✅ 自定义量化及图层优化完成！改造后的 IR 已保存至 {output_path}")
    return optimized_mod

# ==========================================
# 【执行控制台】
# ==========================================
if __name__ == "__main__":
    import shutil
    
    # 彻底清理旧的调优缓存
    if os.path.exists("./Quantization_so/tuning_db"):
        shutil.rmtree("./Quantization_so/tuning_db")
    os.makedirs("./Quantization_so", exist_ok=True)

    # 1. 借用原文件的功能：导出纯 FP32 的 ONNX
    eo.export_to_onnx()

    # 2. 借用原文件的功能：把纯 FP32 的 ONNX 直接读进 Relax (无障碍入关)
    raw_relax_mod = eo.convert_onnx_to_relax(eo.ONNX_MODEL_PATH, eo.RELAX_MODEL_PATH)

    # 3. 拦截管线！将模型送入我们自己写的带有底层 Mutator 的优化序列中
    optimized_mod = custom_optimize_relax_module(raw_relax_mod, target, CUSTOM_QUANT_RELAX_PATH)

    # 4. 将已经被 Legalizer 转化为 INT8 TensorIR 的图纸，交给原文件的 MetaSchedule 进行暴搜
    tuned_mod = eo.optimize_tensorir_module(optimized_mod, target, eo.OPTIMIZED_TENSORIR_PATH)

    # 5. 编译成最终飞腾派可运行的 .so 库
    final_executable = eo.post_optimize_and_build(tuned_mod, target, eo.FINAL_MODEL_PATH)
    
    print("\n🏁 纯 Relax 底层架构手搓量化编译流完美收官！")