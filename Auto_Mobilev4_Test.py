import os
import re
import subprocess

# 【配置区】
ORIGINAL_FILE = "./Mobilev4_Test.py"
RESULTS_FILE = "./Results/Pytorch_and_Tvm/Mobilev4_RESULTS.txt"
BATCH_SIZES = [128]

def main():
    # 1. 读取原始代码内容
    if not os.path.exists(ORIGINAL_FILE):
        print(f"❌ 错误: 找不到原始测试文件 {ORIGINAL_FILE}")
        return

    with open(ORIGINAL_FILE, "r", encoding="utf-8") as f:
        original_code = f.read()

    # 初始化清空或创建结果文件，并写入一个头部
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("🚀 Pytorch和TVM批量 BatchSize 自动化性能测试报告\n")
        f.write("="*60 + "\n\n")

    # 2. 循环处理每一个 Batch Size
    for bs in BATCH_SIZES:
        print("\n" + "="*60)
        print(f"🚀 开始自动化测试 Batch Size: {bs}")
        print("="*60)

        # 复制一份代码用于替换
        new_code = original_code

        # 替换 1: 动态链接库路径
        # 将路径修改为你指定的带通配符路径格式
        new_code = re.sub(
            r'(SO_PATH\s*=\s*["\']).*?(["\'])',
            rf'\g<1>./Nonquantization/Dynamic_so/Final_mobilenetv4_conv_medium_compiled{bs}.so\g<2>',
            new_code
        )

        # 替换 2: DataLoader 中的 batch_size
        new_code = re.sub(
            r'(batch_size\s*=\s*)\d+',
            rf'\g<1>{bs}',
            new_code
        )

        # 替换 3: 预热时的 warmup_batch_size
        new_code = re.sub(
            r'(warmup_batch_size\s*=\s*)\d+',
            rf'\g<1>{bs}',
            new_code
        )

        # 替换 4: 修改 Print 打印信息 (如果有)
        new_code = re.sub(
            r'(输入数据batchsize=)\d+',
            rf'\g<1>{bs}',
            new_code
        )

        new_code = re.sub(
            r'(perf_file_name\s*=\s*f?["\']).*?(["\'])',
            rf'\g<1>./Results/Pytorch_and_Tvm/Perf/perf_report_{{model_type}}_{bs}.txt\g<2>',
            new_code
        )

        temp_script_name = f"./Results/Pytorch_and_Tvm/temp_mobilev4_test_bs{bs}.py"

        # 3. 将修改后的代码写入临时运行文件
        temp_script_name = f"temp_onnx_test_bs{bs}.py"
        with open(temp_script_name, "w", encoding="utf-8") as f:
            f.write(new_code)

        # 4. 使用子进程运行临时脚本，并将输出同时导向控制台和 TXT 文件
        print(f"正在运行临时脚本: {temp_script_name}...")
        
        with open(RESULTS_FILE, "a", encoding="utf-8") as out_f:
            out_f.write(f"\n{'='*60}\n")
            out_f.write(f"▶️ 开始测试模型: Final_mobilenetv4_conv_medium_compiled{bs}.so (BatchSize={bs})\n")
            out_f.write(f"{'='*60}\n")
            out_f.flush()

            try:
                # 相当于在终端执行: sudo python3 temp_onnx_test_bsX.py
                # 使用 Popen 来实时捕获输出
                process = subprocess.Popen(
                    [ "python3","-u", temp_script_name], # 如果不需要sudo，可以删掉 "sudo"
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.STDOUT, 
                    text=True,
                    bufsize=1 # 行缓冲
                )
                
                # 逐行读取输出：既打印到屏幕，也写入到文件
                for line in process.stdout:
                    print(line, end="") 
                    out_f.write(line)
                    out_f.flush() # 确保实时写入磁盘，防止中途崩溃丢失数据
                    
                process.wait()
                
                if process.returncode == 0:
                    print(f"\n✅ Batch Size {bs} 测试完成！\n")
                else:
                    print(f"\n❌ Batch Size {bs} 测试失败！退出码: {process.returncode}\n")
                    
            except Exception as e:
                print(f"\n❌ 运行 Batch Size {bs} 脚本时发生异常: {e}\n")
                out_f.write(f"\n❌ 运行异常: {e}\n")
            finally:
                # 无论成功失败，清理生成的临时 Python 脚本
                if os.path.exists(temp_script_name):
                    os.remove(temp_script_name)

    print(f"🎉 所有 Batch Size 测试任务已结束！")
    print(f"📄 完整的测试报告已保存在: {RESULTS_FILE}")

if __name__ == "__main__":
    main()
