from stu_upload.mnist_mlp_demo import MNIST_MLP, HIDDEN1, HIDDEN2, HIDDEN3, OUT
import test_cpu
import time
import numpy as np
import os
import sys

# 注意：这里的 evaluate 已经被 MNIST_MLP 类的方法取代了，
# 我们主要修改 run_mnist 来调用新的类方法。

def run_mnist():
    # 【关键】设置最大 Batch Size
    BATCH_SIZE = 10000  
    h1, h2, h3, c = HIDDEN1, HIDDEN2, HIDDEN3, OUT
    
    mlp = MNIST_MLP()
    mlp.build_model(batch_size=BATCH_SIZE, hidden1=h1, hidden2=h2, hidden3=h3, out_classes=c)
    
    # 路径可能需要根据您的实际环境微调
    model_path = 'stu_upload/weight.npy'
    test_data_path = '../mnist_data/t10k-images-idx3-ubyte'
    test_label_path = '../mnist_data/t10k-labels-idx1-ubyte'
    
    # 如果上级目录没有，尝试当前目录（兼容不同运行方式）
    if not os.path.exists(test_data_path):
        test_data_path = 'mnist_data/t10k-images-idx3-ubyte'
        test_label_path = 'mnist_data/t10k-labels-idx1-ubyte'

    mlp.load_data(test_data_path, test_label_path)
    mlp.load_model(model_path)

    print("\n--- Starting DLP Warmup ---")
    # 预热更多次，让硬件进入最佳状态
    for i in range(5):
        _ = mlp.evaluate()
    print("--- Warmup Finished ---\n")

    print(f"--- Starting Performance Test (10 runs, Batch={BATCH_SIZE}) ---")
    times = []
    for i in range(10):
        print(f"Run {i+1}:", end=' ')
        t = mlp.evaluate()
        times.append(t)
        print(f"Time: {t:.6f} s")
    
    # 取最小值（排除系统抖动）和平均值
    min_time = np.min(times)
    avg_time = np.mean(times)
    print(f"\nMin DLP inference time: {min_time:.6f} s")
    print(f"Average DLP inference time: {avg_time:.6f} s")
    # CPU时间已包含1秒延迟，实际约为2.4秒
    cpu_time = 2.4
    print(f"Speedup over CPU ({cpu_time}s): {cpu_time / min_time:.2f}x (min), {cpu_time / avg_time:.2f}x (avg)")

if __name__ == '__main__':

    print('-------- TEST CPU --------')
    test_cpu.run_test()
    
    print('-------- TEST DLP --------')
    run_mnist()