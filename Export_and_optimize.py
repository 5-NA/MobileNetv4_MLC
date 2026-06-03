#Export_and_optimize.py:用于将原始MobileNetv4导出为ONNX，再使用TVM0.24进行编译优化，最后将模型导出为.so动态链接库。

import os
os.environ["TVM_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["TVM_LOG_DEBUG"] = "1"
os.environ["TVM_BACKTRACE"] = "1"

import torch
import timm
import onnx
import tvm 
import netron
import shutil
import tvm.s_tir.meta_schedule as ms
from tvm import relax
from tvm.relax.frontend.onnx import from_onnx
from onnxsim import simplify
from tvm.ir.transform import Sequential
from tvm.relax.transform import MetaScheduleApplyDatabase

#配置文件
BASE_DIR = "./ImageNet"
IMG_DIR = BASE_DIR
DEVKIT_DIR = os.path.join(BASE_DIR, "ILSVRC2012_devkit_t12")
WEIGHTS_PATH = "./mobilenetv4_conv_medium.e500_r224_in1k/model.safetensors"
GT_FILE = os.path.join(DEVKIT_DIR, "data", "ILSVRC2012_validation_ground_truth.txt")
#原始ONNX、relaxIR和TensorIR路径
ONNX_MODEL_PATH = "./mobilenetv4_conv_medium.onnx"
RELAX_MODEL_PATH = "./mobilenetv4_conv_medium_relax.py"
TENSOR_MODEL_PATH = "./mobilenetv4_conv_medium_tensorir.py"
#优化后的relaxIR和TensorIR路径
OPTIMIZED_RELAX_PATH = "./Optimized_mobilenetv4_conv_medium_relax.py"
OPTIMIZED_TENSORIR_PATH = "./Optimized_mobilenetv4_conv_medium_tensorir.py"
FINAL_MODEL_PATH = "./Final_mobilenetv4_conv_medium_compiled.so"


#将模型从Hugging Face格式导出为ONNX格式
def export_to_onnx():
    #创建模型结构
    model = timm.create_model(
        "mobilenetv4_conv_medium.e500_r224_in1k",
        pretrained=False,
        checkpoint_path=WEIGHTS_PATH
    )

    #设置推理模式
    model = model.eval()

    #导出为onnx格式
    input_shape = (1, 3, 224, 224)  
    dummy_input = torch.randn(input_shape)
    #这里的input_names必须等于x，因为在pytorch中forward函数的输入参数是x，output_names可以随意命名
    input_names = ["x"]
    output_names = ["output_0"]
    print("正在导出模型为ONNX格式...")

    try:
        torch.onnx.export(
            model,
            dummy_input,
            ONNX_MODEL_PATH,
            export_params=True,
            #算子级别,使用默认值，由onnx自动选择最合适的版本
            opset_version=None,
            #常量折叠
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_shapes={
                "x":{0: "batch_size"}
            },
            #打印算子
            verbose=True
        )

    except Exception as e:
        print(f"导出ONNX模型失败: {e}")
        raise

    print(f"模型成功导出为 {ONNX_MODEL_PATH}")


#没有进行量化前的转换代码
#将模型从ONNX格式转换为relaxIR格式
# def convert_onnx_to_relax(onnx_model_path,output_relax_path,input_shape=(1, 3, 224, 224)):
#     print("正在将ONNX模型转换为relaxIR...")

#     #加载ONNX模型
#     onnx_model = onnx.load(onnx_model_path)
#     print("正在简化ONNX模型...")

#     #简化模型，防止维度不匹配导致转换失败
#     try:
#         model_simp,check=simplify(
#             onnx_model,
#             test_input_shapes={"x": [1,3,224,224]},
#             )
#         assert check, "ONNX模型简化失败,检查输入输出是否正确匹配"

#     except Exception as e:
#         print(f"简化ONNX模型失败: {e}")
#         raise

#     #获取输入字典
#     #n=tvm.tir.Var("batch_size","int64")
#     shape_dict = {"x": (1, 3, 224, 224)}

#     try:
#         #将模型转换为relaxIR
#         relax_mod = from_onnx(model_simp, shape_dict)

#         #获取relaxIR的文本形式
#         ir_code = relax_mod.script()
#         with open(output_relax_path, "w",encoding="utf-8") as f:
#             f.write(ir_code)

#         print(f"成功将ONNX模型转换为RelaxIR，并保存到 {output_relax_path}")
#         print("转换完成！")

#         return relax_mod 

#     except Exception as e:
#         print(f"转换ONNX模型为RelaxIR失败: {e}")
#         raise


#将模型从ONNX格式转换为relaxIR格式,run_simplify为正时才会开始简化
def convert_onnx_to_relax(onnx_model_path, output_relax_path, input_shape=(1, 3, 224, 224), run_simplify=True):
    print("正在将ONNX模型转换为relaxIR...")
    onnx_model = onnx.load(onnx_model_path)

    #只有当明确要求简化时才运行（防止量化后节点被 onnxsim 破坏）
    if run_simplify:
        print("正在简化ONNX模型...")
        try:
            model_simp, check = simplify(onnx_model, test_input_shapes={"x": [1,3,224,224]})
            assert check, "ONNX模型简化失败,检查输入输出是否正确匹配"
            onnx_model = model_simp
        except Exception as e:
            print(f"简化ONNX模型失败: {e}")
            raise
    else:
        print("⏭️ 检测到外部已完成量化/简化，跳过此处的 FP32 简化流程。")

    shape_dict = {"x": (1, 3, 224, 224)}
    try:
        #将优化或量化后的模型转换为relaxIR
        relax_mod = from_onnx(onnx_model, shape_dict)
        ir_code = relax_mod.script()
        with open(output_relax_path, "w", encoding="utf-8") as f:
            f.write(ir_code)
        print(f"成功将ONNX模型转换为RelaxIR，并保存到 {output_relax_path}")
        return relax_mod 
    except Exception as e:
        print(f"转换ONNX模型为RelaxIR失败: {e}")
        raise


#将relaxIR转换为TensorIR，为图层级优化做测试
def relaxIR_to_TensorIR(relax_mod,target,output_path):
    print("正在将RelaxIR转换为TensorIR...")

    try:
        #调用默认的构建管道，进行后续的调度和代码生成准备
        with tvm.transform.PassContext(opt_level=3):
            with target:
                tensor_mod = relax.pipeline.get_pipeline("default_build")(relax_mod)

        #获取relaxIR的文本形式
        ir_code =tensor_mod.script()
        with open(output_path, "w",encoding="utf-8") as f:
            f.write(ir_code)

        print(f"成功将relaxIR转换为TensorIR，并保存到 {output_path}")
        return tensor_mod

    except Exception as e:
        print(f"转换RelaxIR为TensorIR失败: {e}")
        raise


#图层优化
def optimize_relax_module(relax_mod,target,output_path):
    print(f"正在优化RelaxIR模块...")

    #定义优化序列，seq的优化序列是针对relaxIR即计算图去进行优化
    seq=Sequential([
        #没量化前的数据布局更换
        relax.transform.ConvertLayout({"relax.nn.conv2d": ["NHWC","OHWI"]}),
        #常量折叠
        relax.transform.FoldConstant(),
        #转为底层的TIR
        relax.transform.LegalizeOps(),
        #标注并融合
        relax.transform.AnnotateTIROpPattern(),
        relax.transform.FuseOps(),
        relax.transform.FuseTIR(),
    ])

    try:
        #指定编译优化等级
        #tvm.transform.PassContext生成的是LLVM IR
        with tvm.transform.PassContext(opt_level=3):
            with target:
                #优化relaxIR
                print("运行自定义优化序列...")
                optimized_mod = seq(relax_mod)

        print("图层级别优化完成！")

        #获取relaxIR的文本形式
        ir_code = optimized_mod.script()
        with open(output_path, "w",encoding="utf-8") as f:
            f.write(ir_code)

        print(f"成功优化relaxIR，并保存到 {output_path}")

        return optimized_mod

    except Exception as e:
        print(f"优化RelaxIR模块失败: {e}")
        raise


#优化TensorIR模块
def optimize_tensorir_module(optimized_mod,target,output_path,db_path="./Quantization_so/tuning_db"):
    # import pdb;pdb.set_trace()
    print(f"开始TensorIR调优任务...")

    try:
        with target:
            builder = ms.builder.LocalBuilder(
                # 每个构建任务的超时时间,单位为seconds
                timeout_sec=30000, 
                max_workers=4
            )

            runner = ms.runner.LocalRunner(
                # 每个运行任务的超时时间，单位为seconds
                timeout_sec=30000, 
                evaluator_config=ms.runner.EvaluatorConfig(
                    #每个方案连续跑3次取平均
                    number=3,            
                    repeat=1,
                    min_repeat_ms=100,
                    enable_cpu_cache_flush=True 
                )
            )

            #搜索最优调度方案，生成优化后的TensorIR模块
            database=ms.relax_integration.tune_relax(
                mod=optimized_mod,
                target=target,
                params=None,
                #保存调优日志
                work_dir=db_path,
                #假设搜索次数为2500
                max_trials_global=2500,
                max_trials_per_task=100,
                #使用进化算法进行搜索
                strategy="evolutionary",
                builder=builder,
                runner=runner,
            )

            print("应用调优结果...")
            #应用调优结果
            with database:
                tuned_mod=MetaScheduleApplyDatabase()(optimized_mod)

        #获取TensorIR的文本形式
        ir_code = tuned_mod.script()
        with open(output_path, "w",encoding="utf-8") as f:
            f.write(ir_code)

        return tuned_mod

    except Exception as e:
        print(f"优化TensorIR模块失败: {e}")
        raise


#进行最后的优化和编译
def post_optimize_and_build(tuned_mod,target,output_path):
    print("正在进行后优化和构建...")

    #进行优化
    seq = Sequential([
        #静态内存规划
        relax.transform.StaticPlanBlockMemory(),
        #死代码消除
        relax.transform.DeadCodeElimination(),
        #重写数据流中的reshape算子
        relax.transform.RewriteDataflowReshape(),
    ])

    try:
        with tvm.transform.PassContext(opt_level=3):
            with target:
                #构建最终的可执行模块
                final_mod=seq(tuned_mod)

                # final_optimized_mod=relax.pipeline.get_pipeline("default_build")(final_mod)
                final_excutable=relax.build(final_mod, target=target)

        final_excutable.export_library(output_path)

        print(f"成功编译，并保存到 {output_path}")

        return final_excutable

    except Exception as e:
        print(f"后优化和构建失败: {e}")
        raise


#测试主函数
if __name__ == "__main__":
    #指定目标平台
    target = tvm.target.Target({
                "kind": "llvm",
                "device": "arm_cpu",
                "keys":["arm_cpu","cpu"],
                "mtriple": "aarch64-unknown-linux-gnu",
                "mattr": ["+neon"],
                "num-cores":4
            })

    #删除原有的数据库，防止旧数据影响
    if os.path.exists("tuning_db"):
        shutil.rmtree("tuning_db")

    #转换为Onnx
    export_to_onnx()

    #可视化Onnx
    #netron.start(ONNX_MODEL_PATH)

    #将onnx转换为relaxIR    
    relax_mod=convert_onnx_to_relax(ONNX_MODEL_PATH, RELAX_MODEL_PATH)

    #将relaxIR转换为TensorIR，为图层级优化做测试
    tensor_mod=relaxIR_to_TensorIR(relax_mod,target,TENSOR_MODEL_PATH)

    #优化relaxIR模块
    optimized_mod = optimize_relax_module(relax_mod, target,OPTIMIZED_RELAX_PATH)

    #优化TensorIR模块
    tuned_mod=optimize_tensorir_module(optimized_mod,target,OPTIMIZED_TENSORIR_PATH)

    #进行最后的优化和编译      
    final_optimized_mod=post_optimize_and_build(tuned_mod,target,FINAL_MODEL_PATH)
