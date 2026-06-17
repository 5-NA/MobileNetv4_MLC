import multiprocessing as mp
import time
from Inference_work_A import inference_worker, CORE_BIG, MODEL_PATH
from Network_A import network_tx_worker, network_rx_worker

#核心分配方案
#大核/核{2,3}分配给本地TVM
CORE_LOCAL_BIG = CORE_BIG
#小核资源池
CORE_NET_LITTLE = {0,1}             

if __name__ == "__main__":
    TOTAL_SAMPLES =50000
    CHUNK_SIZE = 128

    mp.set_start_method("spawn", force=True)

    task_queue = mp.Queue()
    result_queue = mp.Queue()

    #令牌队列，最多有3个令牌
    token_queue=mp.Queue()
    token_queue.put(1)
    token_queue.put(1)
    token_queue.put(1)

    print(f"📦 [A板] 正在打包索引数据入队 (每包 {CHUNK_SIZE} 张)...")
    for i in range(0, TOTAL_SAMPLES, CHUNK_SIZE):
        task_queue.put((i, min(i + CHUNK_SIZE, TOTAL_SAMPLES)))
        
    # 放两个None：一个给本地大核，一个给网络发送模块
    task_queue.put(None)
    task_queue.put(None)

    #启动本地大核推理
    p_local_tvm = mp.Process(
        target=inference_worker, 
        args=("A板-本地大核", CORE_LOCAL_BIG, MODEL_PATH, task_queue, result_queue)
    )

    #启动小核网络通信模块
    p_net_tx = mp.Process(target=network_tx_worker, args=(CORE_NET_LITTLE, task_queue,token_queue))
    p_net_rx = mp.Process(target=network_rx_worker, args=(CORE_NET_LITTLE, result_queue,token_queue))

    global_start = time.perf_counter()
    p_local_tvm.start()
    p_net_tx.start()
    p_net_rx.start()

    p_local_tvm.join()
    p_net_tx.join()
    p_net_rx.join()

    global_wall_time = time.perf_counter() - global_start

    # 统计结果
    worker_results = {}
    total_correct = 0; 
    total_top5_correct = 0
    global_pure_fps=0.0
    while not result_queue.empty():
        res = result_queue.get()
        worker_results[res["name"]] = res
        total_correct += res["correct"]
        total_top5_correct += res["top5_correct"]
        global_pure_fps+=res["fps"]

    print("\n" + "="*60)
    print(f"🏆 分布式异构压榨测试结束！总耗时: {global_wall_time:.2f}s")
    print("-" * 60)
    actual_samples=0
    for name, res in worker_results.items():
        print(f"🔹 {name} |实际抢单: {res['total']}张 | 纯AI耗时: {res['time']:>8.2f}s | 独立纯FPS: {res['fps']:.2f}")
        #实际处理的图像数量
        actual_samples+=res['total']
    print("-" * 60)
    print(f"🔥 系统总端到端 FPS(含网络与IO): {actual_samples / global_wall_time:.2f}")
    print(f"🚀系统软硬协同纯FPS(无IO理论极限):{global_pure_fps:.2f}")

    if TOTAL_SAMPLES>0:
        print(f"系统综合top-1精度:{(total_correct/actual_samples)*100:.2f}%")
        print(f"系统综合top-5精度:{(total_top5_correct/actual_samples)*100:.2f}%")
    print("="*60)
