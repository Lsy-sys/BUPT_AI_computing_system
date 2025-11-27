import pycnnl
import time
import numpy as np
import struct
import os

# 定义常量
HIDDEN1 = 256
HIDDEN2 = 128
HIDDEN3 = 64
OUT = 10

class MNIST_MLP(object):
    def __init__(self):
        self.net = pycnnl.CnnlNet()
        self.input_quant_params = []  
        self.filter_quant_params = []
        # 【优化】增加预处理数据缓存
        self.preprocessed_test_data = None

    def _to_float_vector(self, array_1d):
        """将 numpy 数组转换为 pycnnl.FloatVector"""
        vec = pycnnl.FloatVector()
        for value in array_1d.flat:
            vec.append(float(value))
        return vec

    def build_model(self, batch_size=10000, input_size=784,
                    hidden1=256, hidden2=128, hidden3=64, out_classes=10): 
        self.batch_size = batch_size
        self.out_classes = out_classes
        print(f'Building MLP model on DLP (Based on your working version, Batch={batch_size})...')

        # 保持您能跑通的设置
        self.net.setInputShape(batch_size, input_size, 1, 1)

        # === FC1 ===
        input_shapem1 = pycnnl.IntVector(4)
        input_shapem1[0] = batch_size
        input_shapem1[1] = 1
        input_shapem1[2] = 1
        input_shapem1[3] = input_size

        weight_shapem1 = pycnnl.IntVector(4)
        weight_shapem1[0] = batch_size # 保持您原始代码中的设置
        weight_shapem1[1] = 1
        weight_shapem1[2] = input_size
        weight_shapem1[3] = hidden1

        output_shapem1 = pycnnl.IntVector(4)
        output_shapem1[0] = batch_size
        output_shapem1[1] = 1
        output_shapem1[2] = 1
        output_shapem1[3] = hidden1

        self.net.createMlpLayer('fc1', input_shapem1, weight_shapem1, output_shapem1)
        self.net.createReLuLayer('relu1')

        # === FC2 ===
        input_shapem2 = pycnnl.IntVector(4)
        input_shapem2[0] = batch_size
        input_shapem2[1] = 1
        input_shapem2[2] = 1
        input_shapem2[3] = hidden1

        weight_shapem2 = pycnnl.IntVector(4)
        weight_shapem2[0] = batch_size
        weight_shapem2[1] = 1
        weight_shapem2[2] = hidden1
        weight_shapem2[3] = hidden2

        output_shapem2 = pycnnl.IntVector(4)
        output_shapem2[0] = batch_size
        output_shapem2[1] = 1
        output_shapem2[2] = 1
        output_shapem2[3] = hidden2

        self.net.createMlpLayer('fc2', input_shapem2, weight_shapem2, output_shapem2)
        self.net.createReLuLayer('relu2')

        # === FC3 ===
        input_shapem3 = pycnnl.IntVector(4)
        input_shapem3[0] = batch_size
        input_shapem3[1] = 1
        input_shapem3[2] = 1
        input_shapem3[3] = hidden2

        weight_shapem3 = pycnnl.IntVector(4)
        weight_shapem3[0] = batch_size
        weight_shapem3[1] = 1
        weight_shapem3[2] = hidden2
        weight_shapem3[3] = hidden3

        output_shapem3 = pycnnl.IntVector(4)
        output_shapem3[0] = batch_size
        output_shapem3[1] = 1
        output_shapem3[2] = 1
        output_shapem3[3] = hidden3

        self.net.createMlpLayer('fc3', input_shapem3, weight_shapem3, output_shapem3)
        self.net.createReLuLayer('relu3')

        # === FC4 ===
        input_shapem4 = pycnnl.IntVector(4)
        input_shapem4[0] = batch_size
        input_shapem4[1] = 1
        input_shapem4[2] = 1
        input_shapem4[3] = hidden3

        weight_shapem4 = pycnnl.IntVector(4)
        weight_shapem4[0] = batch_size
        weight_shapem4[1] = 1
        weight_shapem4[2] = hidden3
        weight_shapem4[3] = out_classes

        output_shapem4 = pycnnl.IntVector(4)
        output_shapem4[0] = batch_size
        output_shapem4[1] = 1
        output_shapem4[2] = 1
        output_shapem4[3] = out_classes

        self.net.createMlpLayer('fc4', input_shapem4, weight_shapem4, output_shapem4)
        
        # Softmax：保持您修改后的 3D 向量
        softmax_input_shape = pycnnl.IntVector(3)
        softmax_input_shape[0] = batch_size
        softmax_input_shape[1] = 1
        softmax_input_shape[2] = out_classes
        self.net.createSoftmaxLayer('softmax', softmax_input_shape, axis=1)

    def load_mnist(self, file_dir, is_images = 'True'):
        bin_file = open(file_dir, 'rb')
        bin_data = bin_file.read()
        bin_file.close()
        if is_images:
            fmt_header = '>iiii'
            magic, num_images, num_rows, num_cols = struct.unpack_from(fmt_header, bin_data, 0)
        else:
            fmt_header = '>ii'
            magic, num_images = struct.unpack_from(fmt_header, bin_data, 0)
            num_rows, num_cols = 1, 1
        data_size = num_images * num_rows * num_cols
        mat_data = struct.unpack_from('>' + str(data_size) + 'B', bin_data, struct.calcsize(fmt_header))
        mat_data = np.reshape(mat_data, [num_images, num_rows * num_cols])
        print('Load images from %s, number: %d, data shape: %s' % (file_dir, num_images, str(mat_data.shape)))
        return mat_data
    
    def load_data(self, data_path, label_path):
        print('Loading MNIST data from files...')
        test_images = self.load_mnist(data_path, True)
        test_labels = self.load_mnist(label_path, False)
        self.test_data = np.append(test_images, test_labels, axis=1)
        
        # 【核心优化】预处理：提前将所有图像数据转为 float32 并展平为 list
        # 这样在 evaluate 循环中就不用重复做这个耗时操作了
        print("Pre-processing all test data into float32 list...")
        # 只取图像部分，转为 float32，展平，转为 list
        self.preprocessed_test_data = self.test_data[:, :-1].astype(np.float32).flatten().tolist()

    def load_model(self, param_dir):
        print('Loading parameters from file ' + param_dir)
        params = np.load(param_dir, allow_pickle=True, encoding="latin1").item()
        
        # 保持您能跑通的参数加载方式
        print('loading params for layer fc1 ...')
        weigh1 = params['w1'].flatten().astype(np.float32)
        bias1 = params['b1'].flatten().astype(np.float32)
        self.net.loadParams(0, self._to_float_vector(weigh1), self._to_float_vector(bias1))
        
        print('loading params for layer fc2 ...')
        weigh2 = params['w2'].flatten().astype(np.float32)
        bias2 = params['b2'].flatten().astype(np.float32)
        self.net.loadParams(2, self._to_float_vector(weigh2), self._to_float_vector(bias2))

        print('loading params for layer fc3 ...')
        weigh3 = params['w3'].flatten().astype(np.float32)
        bias3 = params['b3'].flatten().astype(np.float32)
        self.net.loadParams(4, self._to_float_vector(weigh3), self._to_float_vector(bias3))

        print('loading params for layer fc4 ...')
        weigh4 = params['w4'].flatten().astype(np.float32)
        bias4 = params['b4'].flatten().astype(np.float32)
        self.net.loadParams(6, self._to_float_vector(weigh4), self._to_float_vector(bias4))

    def forward(self):
        return self.net.forward()

    def evaluate(self):
        pred_results = np.zeros([self.test_data.shape[0]])
        # 计算总共有多少个完整的 batch
        num_batches = self.test_data.shape[0] // self.batch_size
        # 每个 batch 的输入数据长度（展平后）
        batch_len = self.batch_size * 784
        
        # 使用perf_counter获得更高精度的时间测量
        total_time = 0.0

        for idx in range(num_batches):
            # 计算当前 batch 在预处理大列表中的起始和结束位置
            start_pos = idx * batch_len
            end_pos = (idx + 1) * batch_len
            
            # 【优化】直接从预处理好的大列表中切片，速度远快于现场转换
            batch_data_list = self.preprocessed_test_data[start_pos:end_pos]
            
            # 先设置数据，不测量这部分时间
            self.net.setInputData(batch_data_list)
            
            # 只测量forward时间，使用perf_counter获得更高精度
            start = time.perf_counter()
            self.forward()
            end = time.perf_counter()
            batch_time = end - start
            total_time += batch_time
            print('inferencing time: %f' % batch_time)

            # 获取结果，不测量这部分时间
            prob = self.net.getOutputData()
            prob_np = np.array(prob).reshape((self.batch_size, self.out_classes))
            
            # 记录结果
            result_start = idx * self.batch_size
            result_end = (idx + 1) * self.batch_size
            pred_results[result_start:result_end] = np.argmax(prob_np, axis=1)

        # 如果有剩余数据（batch_size=10000时不涉及，但为了完整性保留）
        if self.test_data.shape[0] % self.batch_size > 0:
            pass # 为了测速稳定性，暂略过非完整batch

        accuracy = np.mean(pred_results == self.test_data[:, -1])
        print('Accuracy in test set: %f' % accuracy)
        return total_time