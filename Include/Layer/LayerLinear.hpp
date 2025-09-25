#pragma once

#include <string>
#include <cmath>
#include <istream>
#include <ostream>
#include <fstream>
#include <stdexcept>

#include "Layer.hpp"
#include "../Tensor/Tensor.hpp"

namespace SNN {

// 线性层 Layer:也被称为全连接层（Fully Connected Layer）或密集层（Dense Layer）,其核心功能是通过矩阵乘法与偏置实现输入数据的线性变换，数学表达式为： ‌y = Wx + b
// template<typename T, typename = std::enable_if_t<std::is_arithmetic<T>::value && !std::is_same<T,bool>::value>>
template <typename T> class LayerLinear : public LayerWithParam<T> {
private:
    Tensor<T> weight_;  // 权重参数 [inputSize, outputSize]
    Tensor<T> bias_;    // 偏置参数 [outputSize]
    Tensor<T> weightGrad_;  // 权重梯度
    Tensor<T> biasGrad_;    // 偏置梯度
    // Tensor<T> cached_input_; // 缓存输入用于反向传播
    std::shared_ptr<Tensor<T>> cached_input_; // 缓存输入用于反向传播

public:
#pragma region 构造和析构
    // 析构函数
    ~LayerLinear() { }
    // 默认构造函数
    LayerLinear() { this->type_ = "Linear"; }
    // 显示构造函数
    explicit LayerLinear(std::string name, std::size_t inputSize, std::size_t outputSize) : LayerWithParam<T>(name, "Linear", inputSize, outputSize) {
        // 初始化权重 weight_: [in, out]
        // weight_ = Tensor<T>::Create(T{1}, inputSize, outputSize); // 小随机数: 对权重进行初始化：通常使用接近为0的小随机数进行初始化，以避免梯度消失或爆炸
        weight_ = Tensor<T>::Randn(T{0}, T{0.01}, inputSize, outputSize); // 小随机数: 对权重进行初始化：通常使用接近为0的小随机数进行初始化，以避免梯度消失或爆炸
        // 初始化偏置 bias_: [out]  输出 y = X·W + b，若 X 为 [N, in]，则 y 为 [N, out]，b 按输出维度广播到每一行。
        bias_ = Tensor<T>::Create(T{0}, outputSize);
        // 初始化梯度缓存(权重梯度)
        weightGrad_ = Tensor<T>::Create(T{0}, inputSize, outputSize);
        biasGrad_ = Tensor<T>::Create(T{0}, outputSize);   // 偏置梯度
    }

    // 移动构造和拷贝构造
    // 移动赋值和拷贝赋值
#pragma endregion

#pragma region 属性接口
    // 获取 Layer 类型
    std::string Type() const override { return this->type_; }
    // 获取 Layer 名称
    std::string Name() const override { return this->name_; }
    // 是否为带参数层 Layer
    bool hasParam() const override { return true; }
#pragma endregion

#pragma region 功能接口
    // 初始化层间梯度。在训练过程中，每次迭代开始前，需要清除上一次迭代中累积的梯度，以避免梯度累积导致的错误。调用 zeroGrad() 可以确保每次迭代的梯度是新的，从而正确计算当前迭代的梯度
    void zeroGradient() override { weightGrad_.initData(T{0}); biasGrad_.initData(T{0}); }
    // 前向传播 输入 [N,in]，权重 [in,out]，偏置 [out]（按行广播）: 例如，如果输入的是一组数据(batchData)，则 N = batchSize, in 等于每个Item的数据大小
    std::shared_ptr<Tensor<T>> forward(const std::shared_ptr<Tensor<T>>& input) override {         // 缓存输入数据，用于反向传播
        // 参数验证: 输入矩阵行数 应该等于 权重矩阵列数
        if (input->Shape().size() != 2 || input->cols() != weight_.rows()) { throw std::runtime_error("Failure to forward: Input tensor not match the weight matrix."); }
        cached_input_ = input; // input.Clone(true);  // 缓存输入数据指针 用于 backward
        Tensor<T> batchBias = Tensor<T>::Broadcast(bias_, input->rows());
        std::shared_ptr<Tensor<T>> y = std::make_shared<Tensor<T>>(T{0}, input->rows(), weight_.cols());
        (*y) = Tensor<T>::mult((*input), weight_) + batchBias; // (*input) * weight_ + batchBias;
        return y;
    }
    // 反向传播：传入 grad_output [N,out]，返回 grad_input [N,in]，并累计 grad_weight/grad_bias
    std::shared_ptr<Tensor<T>> backward(const std::shared_ptr<Tensor<T>>& grad_output) override {         // 缓存输入数据，用于反向传播
        // 计算权重梯度：dW = X^T * dZ
        // 1.数学原理：根据链式法则，权重梯度等于输入数据的转置乘以输出层的误差梯度
        // 2.公式推导：
        // 设前向传播公式为：Z = XW + b
        //    其中：
        //    X是输入矩阵(batch_size × input_size)
        //    W是权重矩阵(input_size × output_size)
        //    Z是输出矩阵(batch_size × output_size)
        //    根据微积分中的链式法则，权重梯度dW = ∂L / ∂W = (∂L / ∂Z) * (∂Z / ∂W) = Xᵀ * dZ
        // 3.维度分析：
        // Xᵀ维度：(input_size × batch_size)
        //    dZ维度：(batch_size × output_size)
        //    矩阵乘法结果维度：(input_size × output_size)，这与权重矩阵W的维度一致
        // 4.理解要点：
        //    这个计算体现了误差如何通过网络反向传播
        //    每个权重参数的梯度取决于对应的输入特征和输出误差
        //    batch_size维度的乘积实现了对批量数据的梯度累加
        //    转置操作Xᵀ是为了确保矩阵乘法的维度匹配
        // 5.实际意义：
        //    这个梯度将用于权重更新(W = W - η * dW)，使网络朝着减小损失函数的方向调整参数。
        //    这种计算方式是神经网络训练的核心，通过自动微分实现了高效的参数优化
        weightGrad_ = Tensor<T>::mult(cached_input_->transpose(),  (*grad_output));
        // weightGrad_.summary();

        // 计算偏置梯度：db = sum(dZ, axis=0) - 对每列求和
        Tensor<T> ones = Tensor<T>(T{1}, Vec<Size>{1, grad_output->rows()});   // 创建一个行向量[1,N] = {1,1,1,1,1,...,1}
        biasGrad_ = Tensor<T>::mult(ones,  (*grad_output)); // 对每列求和
        // biasGrad_.summary();

        // 计算输入梯度：dX = dZ * Wᵀ
        std::shared_ptr<Tensor<T>> grad_input = std::make_shared<Tensor<T>>(grad_output->rows(), grad_output->cols()); // Tensor<T> grad_input(grad_output->rows(), weight_->rows());
        (*grad_input) = Tensor<T>::mult((*grad_output),  weight_.transpose()); 
        // (*grad_input).summary();
        return grad_input;
    }

    // 前向传播 输入 [N,in]，权重 [in,out]，偏置 [out]（按行广播）
    // Tensor<T> forward(const Tensor<T>& input) override { return input * weight_ + bias_; } // 计算加权和：Z = X * W + B
    // // 反向传播：传入 grad_output，返回对输入的梯度grad_input: grad_in = grad_out ⊙ (x > 0 ? 1 : 0)（需要缓存 x 或 y 的掩码）

    // // 批量前向传播
    // std::shared_ptr<Tensor<T>> forward(const std::shared_ptr<Tensor<T>>& stackInput) override {
    //     cached_input_ = input.Clone(true); // 缓存用于 backward

    // }

    // // 前向传播: 输入 [N,in]，权重 [in,out]，偏置 [out]（按行广播）
    // Tensor<T> forward(const Tensor<T>& input) override {
    //     // 形状检查
    //     if (input.cols() != weight_.rows()) { throw std::invalid_argument("LayerLinear.forward: input.cols must equal weight.rows"); }
    //     if (bias_.size() != weight_.cols()) { throw std::invalid_argument("LayerLinear.forward: bias.size must equal weight.cols"); }
    //     cached_input_ = input.Clone(true); // 缓存用于 backward

    //     // const Size N = input.rows();
    //     // const Size in = input.cols();
    //     // const Size out = weight_.cols();
    //     // Tensor<T> y = Tensor<T>::Create(T{0}, N, out);
    //     // // y[n,o] = sum_i x[n,i]*W[i,o] + b[o]
    //     // for (Size n = 0; n < N; ++n) {
    //     //     for (Size o = 0; o < out; ++o) {
    //     //         T acc = bias_[o];
    //     //         for (Size i = 0; i < in; ++i) {
    //     //             acc += input[{n,i}] * weight_[{i,o}];
    //     //         }
    //     //         y[{n,o}] = acc;
    //     //     }
    //     // }

    //     // // y = X * W + b
    //     // Tensor<T> y = matmul(input, weight_);
    //     // y = addBiasRowwise(y, bias_);
    //     // return y;
    //     return input.Clone(false);
    // }

    // // 反向传播：传入 grad_output [N,out]，返回 grad_input [N,in]，并累计 grad_weight/grad_bias
    // Tensor<T> backward(const Tensor<T>& grad_output) override {
    //     // 形状检查
    //     if (grad_output.cols() != weight_.cols()) {
    //         throw std::invalid_argument("LayerLinear.backward: grad_output.cols must equal weight.cols");
    //     }
    //     if (cached_input_.cols() != weight_.rows()) {
    //         throw std::runtime_error("LayerLinear.backward: cached_input shape lost or mismatched");
    //     }
    //     // grad_b += sum_rows(grad_out)
    //     Tensor<T> gb = reduceSumRows(grad_output);
    //     for (Size o = 0; o < grad_bias_.size(); ++o) grad_bias_[o] = grad_bias_[o] + gb[o];
    //     // grad_W += X^T · grad_out
    //     Tensor<T> gw = matmulLeftTransposed(cached_input_, grad_output);
    //     for (Size i = 0; i < grad_weight_.rows(); ++i) {
    //         for (Size o = 0; o < grad_weight_.cols(); ++o) {
    //             grad_weight_[{i,o}] = grad_weight_[{i,o}] + gw[{i,o}];
    //         }
    //     }
    //     // grad_X = grad_out · W^T
    //     Tensor<T> grad_input = matmulRightTransposed(grad_output, weight_);
    //     return grad_input;
    // }

    // // 反向传播(旧算法)：传入 grad_output [N,out]，返回 grad_input [N,in]，并累计 grad_weight/grad_bias
    // Tensor<T> backward(const Tensor<T>& grad_output) override {
    //     // Tensor<T> input = grad_output.Clone(false);
    //     // /*
    //     // - 已知 grad_out [N, out]，X [N, in]，W [in, out]
    //     // - grad_W = X^T · grad_out（[in, N]×[N, out] => [in, out]）
    //     // - grad_b = 按行对 grad_out 求和 => [out]
    //     // - grad_X = grad_out · W^T（[N, out]×[out, in] => [N, in]）
    //     // */ 
    //     // return input;
    //     const Size N = grad_output.rows();
    //     const Size out = grad_output.cols();
    //     const Size in = weight_.rows();
    //     Tensor<T> grad_input = Tensor<T>::Create(T{0}, N, in);
    //     // grad_b[o] += sum_n grad_out[n,o]
    //     for (Size o = 0; o < out; ++o) {
    //         T sum = T{0};
    //         for (Size n = 0; n < N; ++n) sum += grad_output[{n,o}];
    //         grad_bias_[o] = grad_bias_[o] + sum;
    //     }
    //     // grad_W[i,o] += sum_n X[n,i]*grad_out[n,o]
    //     for (Size i = 0; i < in; ++i) {
    //         for (Size o = 0; o < out; ++o) {
    //             T sum = T{0};
    //             for (Size n = 0; n < N; ++n) sum += cached_input_[{n,i}] * grad_output[{n,o}];
    //             grad_weight_[{i,o}] = grad_weight_[{i,o}] + sum;
    //         }
    //     }
    //     // grad_X[n,i] = sum_o grad_out[n,o]*W[i,o]
    //     for (Size n = 0; n < N; ++n) {
    //         for (Size i = 0; i < in; ++i) {
    //             T sum = T{0};
    //             for (Size o = 0; o < out; ++o) sum += grad_output[{n,o}] * weight_[{i,o}];
    //             grad_input[{n,i}] = sum;
    //         }
    //     }
    //     return grad_input;
    // }

   
 
 
    // void step(float lr) override {
    //     // W -= lr * grad_W; b -= lr * grad_b
    //     for (Size i = 0; i < weight_.rows(); ++i) {
    //         for (Size o = 0; o < weight_.cols(); ++o) {
    //             weight_[{i,o}] = weight_[{i,o}] - static_cast<T>(lr) * grad_weight_[{i,o}];
    //         }
    //     }
    //     for (Size o = 0; o < bias_.size(); ++o) {
    //         bias_[o] = bias_[o] - static_cast<T>(lr) * grad_bias_[o];
    //     }
    // }

    // // —— 扩展接口实现 ——
    // double gradL2Norm2() const override {
    //     double acc = 0.0;
    //     for (Size i = 0; i < grad_weight_.rows(); ++i) {
    //         for (Size o = 0; o < grad_weight_.cols(); ++o) {
    //             const double g = static_cast<double>(grad_weight_[{i,o}]);
    //             acc += g * g;
    //         }
    //     }
    //     for (Size o = 0; o < grad_bias_.size(); ++o) {
    //         const double g = static_cast<double>(grad_bias_[o]);
    //         acc += g * g;
    //     }
    //     return acc;
    // }

    // void scaleGrads(float scale) override {
    //     const T s = static_cast<T>(scale);
    //     for (Size i = 0; i < grad_weight_.rows(); ++i) {
    //         for (Size o = 0; o < grad_weight_.cols(); ++o) {
    //             grad_weight_[{i,o}] = grad_weight_[{i,o}] * s;
    //         }
    //     }
    //     for (Size o = 0; o < grad_bias_.size(); ++o) {
    //         grad_bias_[o] = grad_bias_[o] * s;
    //     }
    // }

    // void applyWeightDecay(float weight_decay) override {
    //     if (weight_decay <= 0.0f) return;
    //     const T wd = static_cast<T>(weight_decay);
    //     for (Size i = 0; i < weight_.rows(); ++i) {
    //         for (Size o = 0; o < weight_.cols(); ++o) {
    //             grad_weight_[{i,o}] = grad_weight_[{i,o}] + wd * weight_[{i,o}];
    //         }
    //     }
    //     // 通常不对 bias 做权重衰减
    // }

    // // 新增：零学习率时的直接参数衰减（仅对权重）
    // void paramDecay(float decay) override {
    //     if (decay <= 0.0f) return;
    //     const T d = static_cast<T>(decay);
    //     for (Size i = 0; i < weight_.rows(); ++i) {
    //         for (Size o = 0; o < weight_.cols(); ++o) {
    //             weight_[{i,o}] = weight_[{i,o}] - d * weight_[{i,o}];
    //         }
    //     }
    //     // 若期望对偏置也做衰减，可开启如下代码
    //     // for (Size o = 0; o < bias_.size(); ++o) {
    //     //     bias_[o] = bias_[o] - d * bias_[o];
    //     // }
    // }

    // void stepSGD(float lr) override { step(lr); }

    // void stepMomentum(float lr, float beta) override {
    //     const T b = static_cast<T>(beta);
    //     if (!has_momentum_state_) {
    //         vel_w_ = Tensor<T>::Create(T{0}, weight_.rows(), weight_.cols());
    //         vel_b_ = Tensor<T>::Create(T{0}, bias_.size());
    //         has_momentum_state_ = true;
    //     }
    //     // v = beta * v + grad; param -= lr * v
    //     for (Size i = 0; i < weight_.rows(); ++i) {
    //         for (Size o = 0; o < weight_.cols(); ++o) {
    //             vel_w_[{i,o}] = b * vel_w_[{i,o}] + grad_weight_[{i,o}];
    //             weight_[{i,o}] = weight_[{i,o}] - static_cast<T>(lr) * vel_w_[{i,o}];
    //         }
    //     }
    //     for (Size o = 0; o < bias_.size(); ++o) {
    //         vel_b_[o] = b * vel_b_[o] + grad_bias_[o];
    //         bias_[o] = bias_[o] - static_cast<T>(lr) * vel_b_[o];
    //     }
    // }

    // void stepAdam(float lr, float beta1, float beta2, float eps) override {
    //     const T b1 = static_cast<T>(beta1);
    //     const T b2 = static_cast<T>(beta2);
    //     const T e = static_cast<T>(eps);
    //     if (!has_adam_state_) {
    //         m_w_ = Tensor<T>::Create(T{0}, weight_.rows(), weight_.cols());
    //         v_w_ = Tensor<T>::Create(T{0}, weight_.rows(), weight_.cols());
    //         m_b_ = Tensor<T>::Create(T{0}, bias_.size());
    //         v_b_ = Tensor<T>::Create(T{0}, bias_.size());
    //         adam_t_ = 0;
    //         has_adam_state_ = true;
    //     }
    //     adam_t_ += 1;
    //     const double t = static_cast<double>(adam_t_);
    //     const double bias_c1 = 1.0 - std::pow(static_cast<double>(beta1), t);
    //     const double bias_c2 = 1.0 - std::pow(static_cast<double>(beta2), t);
    //     const double lr_t = static_cast<double>(lr) * std::sqrt(bias_c2) / bias_c1;
    //     const T lrT = static_cast<T>(lr_t);
    //     for (Size i = 0; i < weight_.rows(); ++i) {
    //         for (Size o = 0; o < weight_.cols(); ++o) {
    //             const T g = grad_weight_[{i,o}];
    //             m_w_[{i,o}] = b1 * m_w_[{i,o}] + (static_cast<T>(1) - b1) * g;
    //             v_w_[{i,o}] = b2 * v_w_[{i,o}] + (static_cast<T>(1) - b2) * (g * g);
    //             const T denom = static_cast<T>(std::sqrt(static_cast<double>(v_w_[{i,o}])) + static_cast<double>(e));
    //             weight_[{i,o}] = weight_[{i,o}] - lrT * (m_w_[{i,o}] / denom);
    //         }
    //     }
    //     for (Size o = 0; o < bias_.size(); ++o) {
    //         const T g = grad_bias_[o];
    //         m_b_[o] = b1 * m_b_[o] + (static_cast<T>(1) - b1) * g;
    //         v_b_[o] = b2 * v_b_[o] + (static_cast<T>(1) - b2) * (g * g);
    //         const T denom = static_cast<T>(std::sqrt(static_cast<double>(v_b_[o])) + static_cast<double>(e));
    //         bias_[o] = bias_[o] - lrT * (m_b_[o] / denom);
    //     }
    // }

    // // —— 新增：当优化器切换或被清空时，重置层内的动量/Adam状态 ——
    // void resetOptimizerState() override {
    //     has_momentum_state_ = false;
    //     has_adam_state_ = false;
    //     adam_t_ = 0;
    //     // 清零状态张量（延迟到下次使用时再懒初始化）
    //     vel_w_ = Tensor<T>();
    //     vel_b_ = Tensor<T>();
    //     m_w_ = Tensor<T>();
    //     v_w_ = Tensor<T>();
    //     m_b_ = Tensor<T>();
    //     v_b_ = Tensor<T>();
    // }

    // —— Legacy text-format save/load removed to avoid duplicate overrides; binary format is used via saveCheckpoint ——
    // (old text save/load disabled)

    // // 测试与诊断用接口：访问权重/偏置（只读与读写）
    // const Tensor<T>& weight() const { return weight_; }
    // const Tensor<T>& bias() const { return bias_; }
    // Tensor<T>& mutable_weight() { return weight_; }
    // Tensor<T>& mutable_bias() { return bias_; }

    // // —— Checkpoint IO ——
    // void save(std::ostream& os) const override {
    //     // 写入权重
    //     {
    //         const uint64_t r = static_cast<uint64_t>(weight_.rows());
    //         const uint64_t c = static_cast<uint64_t>(weight_.cols());
    //         os.write(reinterpret_cast<const char*>(&r), sizeof(r));
    //         os.write(reinterpret_cast<const char*>(&c), sizeof(c));
    //         const uint64_t n = static_cast<uint64_t>(weight_.size());
    //         for (uint64_t i = 0; i < n; ++i) {
    //             const T v = weight_[static_cast<size_t>(i)];
    //             os.write(reinterpret_cast<const char*>(&v), sizeof(T));
    //         }
    //     }
    //     // 写入偏置
    //     {
    //         const uint64_t n = static_cast<uint64_t>(bias_.size());
    //         os.write(reinterpret_cast<const char*>(&n), sizeof(n));
    //         for (uint64_t i = 0; i < n; ++i) {
    //             const T v = bias_[static_cast<size_t>(i)];
    //             os.write(reinterpret_cast<const char*>(&v), sizeof(T));
    //         }
    //     }
    // }

    // void load(std::istream& is) override {
    //     // 读取权重
    //     {
    //         uint64_t r = 0, c = 0; is.read(reinterpret_cast<char*>(&r), sizeof(r)); is.read(reinterpret_cast<char*>(&c), sizeof(c));
    //         weight_ = Tensor<T>::Create(T{0}, static_cast<Size>(r), static_cast<Size>(c));
    //         for (uint64_t i = 0; i < r*c; ++i) { T v; is.read(reinterpret_cast<char*>(&v), sizeof(T)); weight_[static_cast<size_t>(i)] = v; }
    //     }
    //     // 读取偏置
    //     {
    //         uint64_t n = 0; is.read(reinterpret_cast<char*>(&n), sizeof(n));
    //         bias_ = Tensor<T>::Create(T{0}, static_cast<Size>(n));
    //         for (uint64_t i = 0; i < n; ++i) { T v; is.read(reinterpret_cast<char*>(&v), sizeof(T)); bias_[static_cast<size_t>(i)] = v; }
    //     }
    //     // 重建梯度与优化器状态
    //     grad_weight_ = Tensor<T>::Create(T{0}, weight_.rows(), weight_.cols());
    //     grad_bias_ = Tensor<T>::Create(T{0}, bias_.size());
    //     has_momentum_state_ = false; has_adam_state_ = false; adam_t_ = 0;
    // }


    //     void load(std::istream& is) override {
    //     // 读取权重
    //     uint64_t r=0, c=0; is.read(reinterpret_cast<char*>(&r), sizeof(r)); is.read(reinterpret_cast<char*>(&c), sizeof(c));
    //     if (!is) throw std::runtime_error("LayerLinear.load: failed to read weight shape");
    //     weight_ = Tensor<T>::Create(T{0}, static_cast<Size>(r), static_cast<Size>(c));
    //     const uint64_t nW = static_cast<uint64_t>(weight_.size());
    //     for (uint64_t i = 0; i < nW; ++i) {
    //         T v{}; is.read(reinterpret_cast<char*>(&v), sizeof(T));
    //         if (!is) throw std::runtime_error("LayerLinear.load: failed to read weight data");
    //         weight_[static_cast<size_t>(i)] = v;
    // }
    //     // 读取偏置
    //     uint64_t nb=0; is.read(reinterpret_cast<char*>(&nb), sizeof(nb));
    //     if (!is) throw std::runtime_error("LayerLinear.load: failed to read bias size");
    //     bias_ = Tensor<T>::Create(T{0}, static_cast<Size>(nb));
    //     for (uint64_t i = 0; i < nb; ++i) {
    //         T v{}; is.read(reinterpret_cast<char*>(&v), sizeof(T));
    //         if (!is) throw std::runtime_error("LayerLinear.load: failed to read bias data");
    //         bias_[static_cast<size_t>(i)] = v;
    //  }
    //     // 重建梯度与优化器状态
    //     grad_weight_ = Tensor<T>::Create(T{0}, weight_.rows(), weight_.cols());
    //     grad_bias_ = Tensor<T>::Create(T{0}, bias_.size());
    //     has_momentum_state_ = false; // 训练时会懒初始化
    //     has_adam_state_ = false;     // 训练时会懒初始化
    //     adam_t_ = 0;
    //     has_momentum_state_ = false; has_adam_state_ = false; adam_t_ = 0;
    // }

    // 前向传播
    // std::shared_ptr<Tensor<T>> forward(const std::shared_ptr<Tensor<T>>& input) override { return input * weight_ + bias_; } // 计算加权和：Z = X * W + B
    // 批量前向传播
    // std::vector<std::shared_ptr<Tensor<T>>> forward(const std::vector<std::shared_ptr<Tensor<T>>>& inputs) override { return inputs * weight_ + bias_; } // 计算加权和：Z = X * W + B
#pragma endregion

#pragma region 读取保存
    // 保存检查点(快照)：（默认空实现，带参层按需覆盖）
    void save(const std::string& filename) const override {}
    // 加载检查点(快照)：（默认空实现，带参层按需覆盖）
    void load(const std::string& filename) {
        std::ifstream ifs(filename);
        if (!ifs.is_open()) { std::cerr << "无法打开文件: " << filename << std::endl; return; }
       
        std::vector<std::vector<float>> data;
        std::string line;

        while (std::getline(ifs, line)) {
            std::stringstream ss(line);
            std::string value;
            std::vector<float> row;

            while (std::getline(ss, value, ',')) {
                row.push_back(std::stof(value));
            }
            if (!row.empty()) data.push_back(row);
        }
        ifs.close();

        if (data.empty()) {
            std::cerr << "文件为空或格式错误: " << filename << std::endl;
            return ;
        }

        size_t rows = data.size();
        size_t cols = data[0].size();
        weight_ = Tensor<T>::Create(rows, cols);
        // cv::Mat weight(rows, cols, CV_32F);
        // T* dst = weight_.data();
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < cols; j++) {
                weight_[{i,j}] = data[i][j];
                // weight.at<float>(i, j) = data[i][j];
            }
        }

    }
#pragma endregion

private:
#pragma region 内部函数
    // 初始化
    void init() { }
#pragma endregion


};

// namespace {
//     bool registered = []{
//         Layer<float>::register_layer("Dense", [](const nlohmann::json& cfg){
//             return std::make_unique<DenseLayer>(cfg.at("units"));
//         });
//         return true;
//     }();
// }

}