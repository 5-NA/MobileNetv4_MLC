#Auto_compile_batche.py：针对不同的batchsize，用于自动运行Export_and_optimize.py文件，以自动编译生成目标.so动态链接库。

import os
import re
import subprocess

# 【配置区】
ORIGINAL_FILE = "./Quantization_and_export.py"
BATCH_SIZES = [1]

def main():
    # 读取原始代码内容
    if not os.path.exists(ORIGINAL_FILE):
        print(f"错误: 找不到原始文件 {ORIGINAL_FILE}")
        return

    with open(ORIGINAL_FILE, "r", encoding="utf-8") as f:
        original_code = f.read()

    # 循环处理每一个 Batch Size
    for bs in BATCH_SIZES:
        print("\n" + "="*60)
        print(f"🚀 开始自动编译 Batch Size: {bs}")
        print("="*60)
        
        # 复制一份代码用于替换
        new_code = original_code
        
        
        # 替换最终的动态链接库输出路径
        new_code = re.sub(
            r'(FINAL_MODEL_PATH\s*=\s*["\']).*?(["\'])', 
            rf'\1./Final_mobilenetv4_conv_medium_compiled{bs}.so\2', 
            new_code
        )
        
        # 替换 PyTorch 导出 ONNX 时的 input_shape
        new_code = re.sub(
            r'(input_shape\s*=\s*\(\s*)\d+(\s*,\s*3\s*,\s*224\s*,\s*224\s*\))',
            rf'\g<1>{bs}\g<2>',
            new_code
        )
        
        # 替换 ONNX 简化时的 test_input_shapes
        new_code = re.sub(
            r'(test_input_shapes\s*=\s*\{"x":\s*\[\s*)\d+(\s*,\s*3\s*,\s*224\s*,\s*224\s*\]\})',
            rf'\g<1>{bs}\g<2>',
            new_code
        )
        
        #替换 TVM RelaxIR 转换时的 shape_dict
        new_code = re.sub(
            r'(shape_dict\s*=\s*\{"x":\s*\(\s*)\d+(\s*,\s*3\s*,\s*224\s*,\s*224\s*\)\})',
            rf'\g<1>{bs}\g<2>',
            new_code
        )

        # 5. 为了防止多 Batch 编译时 tuning_db 冲突或复用错误，动态重命名数据库文件夹
        new_code = re.sub(
            r'tuning_db',
            f'tuning_db_{bs}',
            new_code
        )
        

        #将修改后的代码写入临时运行文件
        temp_script_name = f"temp_runner_bs{bs}.py"
        with open(temp_script_name, "w", encoding="utf-8") as f:
            f.write(new_code)
            
        # 使用子进程运行临时脚本
        try:
            # 相当于在终端执行: python3 temp_runner_bsX.py
            subprocess.run(["python3", temp_script_name], check=True)
            print(f"\n✅ Batch Size {bs} 编译成功！生成文件: Final_mobilenetv4_conv_medium_compiled{bs}.so\n")
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Batch Size {bs} 编译失败！进程退出码: {e.returncode}\n")
            break # 如果某个 BS 编译失败，可以选择立刻停止后续编译
        finally:
            # 无论成功失败，清理生成的临时 Python 脚本
            if os.path.exists(temp_script_name):
                os.remove(temp_script_name)

    print("🎉 所有 Batch Size 编译任务已结束！")

if __name__ == "__main__":
    main()