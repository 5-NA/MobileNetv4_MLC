AI高效推理优化文件:
Export_and_optimize.py:编译优化文件，使用ONNX和TVM0.24dev0对MobileNetv4_conv_medium进行编译优化，生成动态链接库；
Core_binding.py:核绑定文件，将动态链接库绑定在单个飞腾派的CPU核上；
Inference_work_A.py:主飞腾派上的数据读取和推理文件；
Network_A.py:主飞腾派网络通信文件，用于建立与从飞腾派的网络连接、发送测试数据给从飞腾派和接收从飞腾派的AI计算结果；
Network_B.py:从飞腾派的网络通信文件，用于建立与主飞腾派的网络连接、接受主飞腾派发送的测试数据、对测试数据进行计算、发送AI计算结果；
Main_board_A.py:主飞腾派主函数所在文件，用于创建数据队列、通信进程、启动网络通信模块和本地AI推理服务；
Main_board_B.py:从飞腾派主函数所在文件，用于创建缓冲区、启动网络通信模块和AI推理；

性能测试和辅助文件:
Only_Large_nuclear_binding.py:只进行FTC664/大核绑定文件，将动态链接库绑定在FTC664上，并进行性能测试；
MobileNetv4_Test.py:性能测试脚本，对使用TVM进行编译优化后的MobileNetv4进行性能测试，测试数据集是ImageNet；
comparison.py:性能测试脚本，作品作者用于简单测试代码修改效果；
Original_MobileNetv4.py:性能测试脚本，作者用于对原始的MobileNetv4进行性能测试；(正式测试时不必理会)
Optimized_MobileNetv4.py:性能测试脚本，作者用于对优化后的MobileNetv4进行性能测试；(正式测试时不必理会)
Auto_compile_batches.py:辅助文件，用于自动生成不同batchsize的动态链接库；
Auto_Mobilev4_Test.py:辅助文件，用于自动对不同batchsize的TVM编译优化生成.so进行性能测试；
Auto_ONNX_Test.py:辅助文件，用于对不同batchsiz的ONNX进行性能测试；

最终成果:
Nonquantization:模型量化前文件夹，用于存放未进行量化前产生的相关文件，包括多个batchsize的动态链接库(Dynamic_so)、多个动态链接库的自动调优日志(Log)和记录(tuning_db)、编译调优产生的IR文件(IR)；
Quantization:模型量化文件夹，用于存放进行量化后产生的相关文件，包括多个batchsize的动态链接库(Dynamic_so)、多个动态链接库的自动调优日志(Log)和记录(tuning_db)、编译调优产生的IR文件(IR)；  --由于目前量化部分未完全实现，故此文件夹可暂时忽略
Results:模型性能测试文件夹，用于存放三个阶段的优化结果；

模型与数据集:
mobilenetv4_conv_medium.e500_r224_in1k:原始MobileNetv4文件夹，包括模型框架、模型权重文件等；
ImageNet:ImageNet数据集和标签；
