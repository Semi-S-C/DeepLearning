// #pragma once

// #include <string>
// #include <memory>
// #include <random>
// #include <algorithm>    // std::shuffle

// #include "../Utils/Types.hpp"
// #include "../Layer/Layer.hpp"
// #include "../Tensor/Tensor.hpp"
// #include "../Loss/Loss.hpp"
// #include "../Optimizer/Optimizer.hpp"

// #include "Network.hpp"
// // #include "../Optimizer/Optimizer.hpp"

// namespace SNN {

// // 顺序神经网络：按添加顺序串联各层
// template<typename T> class NetworkSequential : public Network<T> {
// public:
// #pragma region 构造和析构
//     // 默认构造函数
//     NetworkSequential() : Network<T>("", "Sequential") {}
//     // 显示构造函数
//     explicit NetworkSequential(std::string name) : Network<T>(name, "Sequential") {}
// #pragma endregion

// #pragma region 属性函数
//     // // 添加层
//     // void addLayer(std::unique_ptr<Layer<T>> layer) override { this->layerList_.push_back(std::move(layer)); }
//     // // 设置参数: [loss: 损失函数()] [optimizer: 优化器()] [learningRate: 学习率]
//     // virtual void setParam(std::string loss, std::string optimizer, size_t batchSize = 32, float learningRate = 0.001f) { loss_ = loss; optimizer_ = optimizer; batchSize_ = batchSize; learningRate_ = learningRate; }
    
// #pragma endregion

// #pragma region 接口函数
//     // void buildGraph() override { /* 顺序网络无需显式计算图构建 */ }

// #pragma endregion


//     // // 设置参数（学习率等）
//     // void setParam(std::string loss, std::string optimizer, float learningRate = 0.001f) override {
//     //     this->loss_ = std::move(loss);
//     //     this->optimizer_ = std::move(optimizer);
//     //     this->learningRate_ = learningRate;
//     // }


//     // // 前向推理（单样本/单批）
//     // Tensor<T> forward(Tensor<T>& input) override {
//     //     Tensor<T> x = input.Clone(true);
//     //     // for (auto& l : this->layerList_) {
//     //     //     x = l->forward(x);
//     //     // }
//     //     return x;
//     // }

//     // // 批量前向
//     // Vec<Tensor<T>> forward(Vec<Tensor<T>>& inputs) override {
//     //     Vec<Tensor<T>> outputs;
//     //     // outputs.reserve(inputs.size());
//     //     // for (auto& in : inputs) {
//     //     //     outputs.push_back(forward(in));
//     //     // }
//     //     return outputs;
//     // }

//     // // 反向传播：这里的 input 实际作为上游梯度grad_out使用
//     // Tensor<T> backward(Tensor<T>& input) override {
//     //     Tensor<T> grad = input.Clone(true);
//     //     // for (Index i = static_cast<Index>(this->layerList_.size()) - 1; i >= 0; --i) {
//     //     //     grad = this->layerList_[static_cast<size_t>(i)]->backward(grad);
//     //     //     if (i == 0) break; // 防止无符号循环
//     //     // }
//     //     return grad;
//     // }

//     // // 批量反向
//     // Vec<Tensor<T>> backward(Vec<Tensor<T>>& inputs) override {
//     //     Vec<Tensor<T>> grads;
//     //     // grads.reserve(inputs.size());
//     //     // for (auto& g : inputs) grads.push_back(backward(g));
//     //     return grads;
//     // }

//     // // 训练（单批）：返回{loss, acc}，此处acc占位为0
//     // std::pair<float,float> train(const std::shared_ptr<Tensor<T>>& input, const std::shared_ptr<Tensor<T>>& target) override {
//     //     // // 1) 清零梯度
//     //     // for (auto& l : this->layerList_) l->zeroGrad();
//     //     // // 2) 前向
//     //     // Tensor<T> pred = forward(input);
//     //     // // 3) 损失与梯度
//     //     // float loss = LossMSE<T>::compute(pred, target);
//     //     // Tensor<T> grad = LossMSE<T>::gradient(pred, target);
//     //     // // 4) 反向
//     //     // backward(grad);
//     //     // // 5) 参数更新（SGD）
//     //     // for (auto& l : this->layerList_) if (l->hasParam()) l->step(this->learningRate_);
//     //     // return {loss, 0.0f};
//     //     return {0.0f, 0.0f};
//     // }

//     // 批量训练：返回平均loss与占位acc
//     // std::pair<float,float> train(Vec<Tensor<T>>& inputs, Vec<Tensor<T>>& targets) override {
//     std::pair<float, float> train(const std::vector<std::shared_ptr<Tensor<T>>>& inputs, const std::vector<std::shared_ptr<Tensor<T>>>& targets) override {

//         for (int epoch = 0; epoch < this->epochs_; ++epoch) {
//             float sumLoss = 0.0f;  // 训练的目的是让总损失达到最小, 这里初始化每个 epoch 的总损失 sumLoss = 0
//             int correct = 0;

//             // 每轮数据训练之前，先打乱训练数据：使用随机种子创建随机索引
//             std::vector<size_t> indices(inputs.size());    // 创建索引容器:初始化与训练图像集大小相同的size_t类型向量，用于存储后续生成的索引
//             std::iota(indices.begin(), indices.end(), 0);  // 填充连续索引:使用std::iota算法生成从0开始的连续递增(整数)序列（0,1,2,...,N-1），对应原始图像的顺序索引
//             // std::shuffle(indices.begin(), indices.end(), std::mt19937{ std::random_device{}() });  //随机打乱顺序:通过Mersenne Twister随机数引擎（mt19937）配合硬件熵源（random_device）对索引进行高质量随机排列，这种打乱方式可确保：1.每个排列结果概率均等 2.避免伪随机数的周期性重复 3.适用于需要严格随机性的场景

//             // 按照批大小训练数据
//             for (size_t i = 0; i < indices.size(); i += static_cast<size_t>(this->batchSize_)) {
//                 // 获取批数据
//                 std::vector<std::shared_ptr<Tensor<T>>> batchInputs;
//                 std::vector<std::shared_ptr<Tensor<T>>> batchTargets;
//                 size_t end = std::min(i + this->batchSize_, indices.size());
//                 for (size_t j = i; j < end; ++j) {
// 					batchInputs.push_back(inputs[indices[j]]);     //添加随机打乱后的图像
//                     batchTargets.push_back(targets[indices[j]]);
//                 }

//                 // 前向传播和反向传播，返回当前批次的总损失和准确率
//                 auto result = trainBatch(batchInputs, batchTargets);

//                 //累计损失和准确率
//                 float loss = result.first;
//                 float acc = result.second;
//                 sumLoss += loss;
//                 correct += static_cast<int>(acc * batchInputs.size());
//             }

//             // 计算当前Epoch的验证集准确率
//             // float val_acc = evaluate(verifyImages, verifyLabels);
//             // std::cout << "Epoch " << epoch + 1 << "/" << epochs
//             //     << " - Loss: " << std::fixed << std::setprecision(4) << sumLoss / trainImages.size()
//             //     << " - Train Acc: " << std::fixed << std::setprecision(4) << static_cast<float>(correct) / trainImages.size()
//             //     << " - Val Acc: " << std::fixed << std::setprecision(4) << val_acc << std::endl;

//             // 早停机制
//             //if (val_acc > best_val_acc) {
//             //    best_val_acc = val_acc;
//             //    no_improve_count = 0;
//             //    // 保存最佳模型
//             //}
//             //else {
//             //    no_improve_count++;
//             //    if (no_improve_count >= patience) {
//             //        std::cout << "Early stopping at epoch " << epoch << std::endl;
//             //        break;
//             //    }
//             //}
//         }

//         // double sum = 0.0;
//         // const Size N = static_cast<Size>(inputs.size());
//         // for (Size i = 0; i < N; ++i) {
//         //     auto res = train(inputs[i], targets[i]);
//         //     sum += res.first;
//         // }
//         // return { static_cast<float>(sum / (N > 0 ? N : 1)), 0.0f };
//         return {0.0f, 0.0f};
//     }

//     // 批推理

//     // 批训练
//     std::pair<float, float> trainBatch(const std::vector<std::shared_ptr<Tensor<T>>>& inputs, const std::vector<std::shared_ptr<Tensor<T>>>& targets, bool isTrain = true) {
//         // 参数验证
//         if (inputs.empty() || targets.empty()) { return { 0.0f, 0.0f }; }

//         // 初始化过程变量
//         float totalLoss = 0; int correct = 0;
//         for (auto& layer : this->layers_) { layer->initGradient(); } // 清理梯度 layerGradients.clear();

//         // 数据前处理 (例如 图像增强 等)

//         // 将输入数据和真实标签数据按行堆叠, 形成一个批次矩阵
//         std::shared_ptr<Tensor<T>> batchTarget = stackBatch(targets); // 将标签数据按行堆叠
//         std::shared_ptr<Tensor<T>> batchInput = stackBatch(inputs); // 将输入数据按行堆叠
//         std::shared_ptr<Tensor<T>> batchOutput = batchInput;

//         // 前向传播
//         for (auto& layer : this->layers_) { 
//             batchOutput = layer->forward(batchOutput); 
//         }

//         // 计算损失：
    
//         // 根据模式选择分支：计算反向传播梯度，但不更新参数
//         if (isTrain == false) {
//             // 推理模式：只需要拿到预测概率 / log(its)
//             // 可以计算准确率 / 打印预测值等
//             // correct = count_correct(outputs, targets);  //计算准确率
//             // std::cout << " - total_loss: " << totalLoss << " - correct: " << correct << std::endl;

//             // 例如：取最大概率的类别作为预测
//             int correct = 0;
//             for (Size n = 0; n < batchOutput->rows(); ++n) {
//                 int pred_class = batchOutput->argmaxRow(n);   // 预测类别
//                 int true_class = batchTarget->argmaxRow(n);   // 真实类别
//                 if (pred_class == true_class) correct++;
//             }
//             float acc = static_cast<float>(correct) / static_cast<float>(batchOutput->rows()); // 计算准确率
//             std::cout << "accuracy: " << acc << std::endl;
//         } else {
//             // 训练模式：
//             // 1.计算损失
//             float meanLoss = Loss<T>::compute(batchOutput, batchTarget, this->loss_);
//             std::cout << "meanLoss: " << meanLoss;
//             // 检测平均损失是否为 NaN/Inf ：在浮点数中，NaN（Not a Number）有个特点：任何涉及 NaN 的比较结果都是 false，包括它和自己比较。例如：NaN == NaN 的结果是 false。所以 !(loss == loss) 的逻辑就是在检查 loss 是否为 NaN。
//             if (!(meanLoss == meanLoss) || std::isinf(meanLoss)) { std::cout << "NetworkSequential.train: meanLoss is NaN or Inf, lr=" << this->learningRate_; }

//             // 2.计算损失对输出的梯度
//             std::shared_ptr<Tensor<T>> grad = Loss<T>::gradient(batchOutput, batchTarget);

//             // 3.反向传播 (backward)
//             if (this->layers_.back()->type() == "Softmax") {
//                 // 特殊情况：最后一层是 Softmax
//                 // gradient 给的是 dL/dp，需要先经过 softmax.backward 得到 dL/dz
//                 grad = this->layers_.back()->backward(grad);

//                 // 然后继续反向传播前面的层（倒数第二层开始）
//                 for (auto it = this->layers_.rbegin() + 1; it != this->layers_.rend(); ++it) {
//                     grad = (*it)->backward(grad);
//                 }
//             } else {
//                 // 普通情况：最后一层不是 Softmax
//                 // gradient 已经是 dL/dOutput，直接进入标准反向传播
                
//                 // 第二步：从输出层向输入层逐层反向传播梯度, 数学原理：应用链式法则计算每层的梯度, 遍历顺序：从最后一层(L)到第一层(1)
//                 for (int i = static_cast<int>( this->layers_.size()) - 1; i >= 0; --i) {
//                     // 调用当前层的反向传播函数
//                     // 数学含义：计算当前层对前一层的梯度传播
//                     // grad_input = layers[i].backward(grad_output)
//                     // 
//                     // 在每层的backward函数中通常执行：
//                     // 1. 计算权重梯度：∂L/∂W^(i) = grad × (a^(i-1))^T
//                     // 2. 计算偏置梯度：∂L/∂b^(i) = sum(grad, axis=0)
//                     // 3. 计算传播到前一层的梯度：grad_prev = W^(i)^T × grad ⊙ σ'(z^(i-1))
//                     // 4. 返回grad_prev用于下一次迭代
//                     grad = this->layers_[i]->backward(grad);

//                     // 存储当前层的梯度信息
//                     // 用途：
//                     // 1. 调试和监控：观察各层梯度的分布和变化
//                     // 2. 梯度裁剪：防止梯度爆炸
//                     // 3. 分析收敛性：检查梯度是否趋于零（梯度消失）
//                     // 4. 可视化：绘制梯度流动图
//                     // layerGradients.push_back(grad.clone());
//                 }
//             }

//             // 使用优化器更新参数
//             Optimizer<T>::zero(this->layers_);
//             Optimizer<T>::update(this->layers_, this->learningRate_, this->loss_);
//             // for (auto& layer : this->layers_) { 
//             //     layer->updateParams(this->learningRate_); 
//             // }

//         //     // 训练模式：
//         //     // ---- (a) 计算损失 ----
//         //     float meanLoss = Loss<T>::compute(*batchOutput, *batchTarget);
//         //     std::cout << "meanLoss: " << meanLoss << std::endl;

//         //     // ---- (b) 计算损失对输出的梯度 ----
//         //     // 注意：如果最后一层是 Softmax，这里得到的是 dL/dp，需要传给 softmax.backward
//         //     std::shared_ptr<Tensor<T>> grad = Loss<T>::gradient(batchOutput, batchTarget);

//         //     // ---- (c) 反向传播 (backward) ----
//         //     // 注意：要反向遍历 layers_
//         //     for (auto it = this->layers_.rbegin(); it != this->layers_.rend(); ++it) {
//         //         grad = (*it)->backward(grad);  
//         //     }

//         //     // ---- (d) 更新参数 ----
//         //     for (auto& layer : this->layers_) { 
//         //         layer->updateParams(this->learningRate_); 
//         //     }
//         // }

//         // (a) 计算平均损失

//             // 1.计算损失
//             float meanLoss = Loss<T>::compute(batchOutput, batchTarget, this->loss_);// "CROSS_ENTROPY");
//             std::cout << "meanLoss: " << meanLoss;// << " - correct: " << correct << std::endl;
//             // 检测平均损失是否为 NaN/Inf ：在浮点数中，NaN（Not a Number）有个特点：任何涉及 NaN 的比较结果都是 false，包括它和自己比较。例如：NaN == NaN 的结果是 false。所以 !(loss == loss) 的逻辑就是在检查 loss 是否为 NaN。
//             if (!(meanLoss == meanLoss) || std::isinf(meanLoss)) {
//                 std::cout << "NetworkSequential.train: meanLoss is NaN or Inf, lr=" << this->learningRate_;
//                 // LOG(WARNING) << "NetworkSequential.train: meanLoss is NaN or Inf, lr=" << this->learningRate_;
//             }

//         // 2. 计算损失对输出的梯度 dL/dp ： 注意：如果最后一层是 Softmax，这里得到的是 dL/dp，需要传给 softmax.backward
//         std::shared_ptr<Tensor<T>> grad;
//         if (this->layers_.back()->type() == "Softmax") {
//             grad = Loss<T>::gradient(batchOutput, batchTarget);
//             grad = this->layers_.back()->backward(grad);  // 专门处理 Softmax 的梯度传播
//         } else {
//             grad = Loss<T>::gradient(batchOutput, batchTarget);
//         }
//         // // 2. 计算损失对输出的梯度 dL/dp ： 注意：如果最后一层是 Softmax，这里得到的是 dL/dp，需要传给 softmax.backward
//         // std::shared_ptr<Tensor<T>> gradLoss = Loss<T>::gradient(batchOutput, batchTarget);

//         // 3. 反向传播 (从最后一层开始)
//         for (auto& layer : this->layers_) { 
//             grad = layer->backward(grad); 
//             // std::cout << "run backward: " << layer->Name() << std::endl;
//             // grad->summary(); 
//         } // 清理梯度 layerGradients.clear();

        
//         // 4. 参数更新
//         for (auto& layer : this->layers_) {
//             layer->updateParams(this->learningRate_); // 假设你在每层里实现了 update
//         }
  
//         // 反向传播 计算梯度

//         // 第一步：计算输出层的初始梯度
//         // 数学原理：对于交叉熵损失函数和Softmax激活函数的组合
//         // ∂L/∂ŷ = (ŷ - y) / N
//         // 其中：
//         // - outputs (ŷ): 网络预测输出 (batch_size × num_classes)
//         // - targets (y): 真实标签的one-hot编码 (batch_size × num_classes)
//         // - inputs.size(): 批量大小N，用于梯度归一化
//         // - 除以批量大小是为了计算平均梯度，避免梯度随批量大小线性增长
//         Tensor<T> grad = (batchOutput - targets) / static_cast<float>(inputs.size());

//         // 第二步：从输出层向输入层逐层反向传播梯度
//         // 数学原理：应用链式法则计算每层的梯度
//         // 遍历顺序：从最后一层(L)到第一层(1)
//         for (int i = static_cast<int>(this->layers_.size()) - 1; i >= 0; --i) {

//             // 调用当前层的反向传播函数
//             // 数学含义：计算当前层对前一层的梯度传播
//             // grad_input = layers[i].backward(grad_output)
//             // 
//             // 在每层的backward函数中通常执行：
//             // 1. 计算权重梯度：∂L/∂W^(i) = grad × (a^(i-1))^T
//             // 2. 计算偏置梯度：∂L/∂b^(i) = sum(grad, axis=0)
//             // 3. 计算传播到前一层的梯度：grad_prev = W^(i)^T × grad ⊙ σ'(z^(i-1))
//             // 4. 返回grad_prev用于下一次迭代
//             grad = this->layers_[i]->backward(grad);

//             // 存储当前层的梯度信息
//             // 用途：
//             // 1. 调试和监控：观察各层梯度的分布和变化
//             // 2. 梯度裁剪：防止梯度爆炸
//             // 3. 分析收敛性：检查梯度是否趋于零（梯度消失）
//             // 4. 可视化：绘制梯度流动图
//             // layerGradients.push_back(grad.clone());
//         }

//         // 更新参数(权重和偏置)
//         // for (auto& layer : layers) {
//         //     if (optimizerType == "adam") {
//         //         layer.update_adam(learningRate);
//         //     }
//         //     else {
//         //         layer.update_sgd(learningRate);
//         //     }
//         // }

//         // 返回当前批次的总损失和准确率
//         // return { totalLoss, static_cast<float>(correct) / inputs.size() };

//         // 返回批前向传播结果
//         // return outputs;
//         return {0.0f, 0.0f};
//         }
//     }

//     // 问题：数据堆叠应该在加载数据集的时候，就堆叠存放在一起，每个样本只不过是对该数据的切片访问，这样后面在训练的过程避免再次堆叠(因数据拷贝和赋值而影响效率)

//     // 堆叠数据(默认按行)，返回
//     std::shared_ptr<Tensor<T>> stackBatch(const std::vector<std::shared_ptr<Tensor<T>>>& inputs, int mode = 0) {
//         if (inputs.empty()) {
//             throw std::runtime_error("Input tensor list is empty.");
//         }

//         // 1. 检查所有 Tensor 形状一致
//         auto base_shape = inputs[0]->Shape();
//         for (const auto& t : inputs) {
//             if (t->Shape() != base_shape) {
//                 throw std::runtime_error("All inputs must have the same shape to stack.");
//             }
//         }

//         // 2. 计算 batch 维度和新形状
//         size_t batch_size = inputs.size();
//         size_t item_size = inputs[0]->size();
//         // std::vector<size_t> new_shape;
//         // new_shape.push_back(batch_size);
//         // new_shape.insert(new_shape.end(), base_shape.begin(), base_shape.end());

//         // 3. 创建大矩阵
//         auto stacked = std::make_shared<Tensor<T>>(batch_size, item_size);
//         // size_t single_size = 1;
//         // for (auto d : base_shape) single_size *= d;

//         // 4. 按顺序拷贝数据
//         T* dst = stacked->data();
//         for (size_t i = 0; i < batch_size; ++i) {
//             const T* src = inputs[i]->data();
//             std::memcpy(dst + i * item_size, src, item_size * sizeof(T));
//         }

//         return stacked;
//     }

//     // // 评估：返回平均损失
//     // float evaluate(const std::vector<std::shared_ptr<Tensor<T>>>& inputs, const std::vector<std::shared_ptr<Tensor<T>>>& targets) override {
//     // // float evaluate(Vec<Tensor<T>>& inputs, Vec<Tensor<T>>& targets) override {
//     //     // double sum = 0.0;
//     //     // const Size N = static_cast<Size>(inputs.size());
//     //     // for (Size i = 0; i < N; ++i) {
//     //     //     Tensor<T> pred = forward(inputs[i]);
//     //     //     sum += LossMSE<T>::compute(pred, targets[i]);
//     //     // }
//     //     // return static_cast<float>(sum / (N > 0 ? N : 1));
//     //     return 0.0f;
//     // }
// };

// }