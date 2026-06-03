import os
import time
import zmq
import queue
import numpy as np
from torch.utils.data import DataLoader, Subset
from Nuclear_binding import ImageNetFlatDataset, IMG_DIR, GT_FILE, DEVKIT_DIR

#本机为主飞腾派/A板，另外一块参与AI计算的飞腾派作为从飞腾派/B板
#B板的IP
BOARD_B_IP = "192.168.1.107"
#发送图像给从飞腾派/B板的端口
PORT_TX = 5555  
#接收从飞腾派/B板的计算结果
PORT_RX = 5556

def network_tx_worker(core_ids, task_queue,token_queue):
    """
    负责从队列读取索引，加载图像，发送给B板 (绑定在小核)
    """
    os.sched_setaffinity(0, core_ids)
    print(f"[A板-网络发送] 启动！绑定核心: {core_ids} | 目标IP: {BOARD_B_IP}")

    context = zmq.Context()
    socket = context.socket(zmq.PUSH)
    # 如果B板双缓冲满了，底层TCP窗口会关闭，令牌数量设为3，允许网络底层有一点点弹性缓存
    socket.setsockopt(zmq.SNDHWM, 3)
    socket.connect(f"tcp://{BOARD_B_IP}:{PORT_TX}")

    #初始化数据
    import timm
    dummy_model = timm.create_model("mobilenetv4_conv_medium.e500_r224_in1k", pretrained=False)
    data_config = timm.data.resolve_model_data_config(dummy_model)
    data_config['input_size'] = (3, 224, 224)
    transform = timm.data.create_transform(**data_config, is_training=False)
    dataset = ImageNetFlatDataset(IMG_DIR, GT_FILE, DEVKIT_DIR, transform=transform)

    total_sent = 0
    while True:
        #必须抢到令牌才能去抢数据
        #如果超过100s还没归还令牌，说明B板出现异常
        try:
            token_queue.get(timeout=100)
        #token_queue.get(timeout=30)
        except queue.Empty:
            print("超过30s还没收到令牌，B板可能出现问题")
            break;
        
        #查看队列中剩余的数据块，防止长尾效应导致A板空等
        try:
            #查看B板还剩多少数据块需要进行计算
            in_flight=3-token_queue.qsize()

            #查看队列中剩下的数据数量，不包含None数据
            real_left=task_queue.qsize()-2

            if real_left>0 and in_flight>real_left:
                token_queue.put(1)
               	time.sleep(0.5)
                continue
        except NotImplementedError:
            pass

        #从数据队列中抢数据
        chunk = task_queue.get()
        if chunk is None:
            socket.send_json({"command": "stop"})
            break

        start_idx, end_idx = chunk
        subset = Subset(dataset, range(start_idx, end_idx))
        #批量加载图像
        dataloader = DataLoader(subset, batch_size=end_idx - start_idx, shuffle=False, num_workers=0,drop_last=True)

        for images, labels in dataloader:
            img_np = images.numpy() 

            #发送元数据
            metadata = {
                "command": "infer",
                "batch_size": images.shape[0],
                "labels": labels.numpy().tolist() 
            }
            socket.send_json(metadata, flags=zmq.SNDMORE)
            
            #发送裸字节流
            #copy=False 强制使用底层的 C 语言指针传递，绕过 Python GC
            socket.send(img_np, copy=False)
            #socket.send(img_np)

            total_sent += images.shape[0]
            print(f"[A板-网络发送] 已向B板发送数据块: {start_idx} -> {end_idx}")

def network_rx_worker(core_ids, result_queue,token_queue):
    """
    负责接收 B 板计算结果并汇入主结果队列 (绑定在另一个小核)
    """
    os.sched_setaffinity(0, core_ids)
    print(f"[A板-网络接收] 启动！绑定核心: {core_ids} | 监听端口: {PORT_RX}")

    context = zmq.Context()
    socket = context.socket(zmq.PULL)
    socket.bind(f"tcp://0.0.0.0:{PORT_RX}")

    b_stats = {"time": 0.0, "total": 0, "correct": 0, "top5_correct": 0}

    while True:
        msg = socket.recv_json()
        if msg.get("command") == "stop":
            break

        if msg.get("command") == "result":
            b_stats["total"] += msg["batch_size"]
            b_stats["correct"] += msg["correct"]
            b_stats["top5_correct"] += msg["top5"]
            b_stats["time"] += msg["time"]
            print(f"[A板-网络接收] 收到B板回调，已处理总量: {b_stats['total']}")
            #B板算完1块数据，令牌数量+1
            token_queue.put(1)

    # 汇入总结果队列
    fps = b_stats["total"] / b_stats["time"] if b_stats["time"] > 0 else 0
    result_queue.put({
        "name": "B板-分布式大核",
        "time": b_stats["time"],
        "fps": fps,
        "correct": b_stats["correct"],
        "top5_correct": b_stats["top5_correct"],
        "total": b_stats["total"]
   })
