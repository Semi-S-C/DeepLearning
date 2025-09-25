// #pragma once

// #include <string>
// #include <cmath>

// #include "Layer.hpp"
// #include "../Tensor/Tensor.hpp"

// namespace SNN {

// using namespace std;

// // Softmax : 主要用于多分类问题，通过将神经网络输出转化为概率分布，实现类别预测 
// // template<typename T, typename = std::enable_if_t<std::is_arithmetic<T>::value && !std::is_same<T,bool>::value>>
// template <typename T> class LayerSoftmax : public LayerWithoutParam<T> {
// private:
//     Tensor<T> cached_output_; // 缓存前向输出用于反向传播
//     bool fused_ce_backward_ = false; // 与交叉熵融合的反向传播开关
// public:
// #pragma region 构造和析构
//     // 析构函数
//     ~LayerSoftmax() { }
//     // 默认构造函数
//     LayerSoftmax() { this->type_ = "Softmax"; }
//     // 显示构造函数
//     explicit LayerSoftmax(string name) : LayerWithoutParam<T>(name, "Softmax") { }
// #pragma endregion

// #pragma region 接口函数
//     // 前向传播：按行进行softmax（每一行代表一个样本，按列计算概率）
//     Tensor<T> forward(const Tensor<T>& input) override { 
//         // Tensor<T> output = input.Clone(false);
//         // // 需要加上数值稳定的实现（减去每行最大值再 exp，再按行归一化）
//         const Size N = input.rows();
//         const Size C = input.cols();
//         Tensor<T> output = Tensor<T>::Create(T{0}, N, C);
//         for (Size n = 0; n < N; ++n) {
//             // 1) 找每行最大值用于数值稳定
//             T maxv = input[{n,0}];
//             for (Size c = 1; c < C; ++c) {
//                 T v = input[{n,c}];
//                 if (v > maxv) maxv = v;
//             }
//             // 2) 计算exp(x - max)并求和
//             T sum = T{0};
//             for (Size c = 0; c < C; ++c) {
//                 T e = static_cast<T>(std::exp(static_cast<double>(input[{n,c}] - maxv)));
//                 output[{n,c}] = e;
//                 sum += e;
//             }
//             // 3) 归一化
//             for (Size c = 0; c < C; ++c) {
//                 output[{n,c}] = output[{n,c}] / sum;
//             }
//         }
//         cached_output_ = output.Clone(true);
//         return output;
//     } 
    
//     // // 前向传播
//     // std::vector<std::shared_ptr<Tensor<T>>> forward(const std::vector<std::shared_ptr<Tensor<T>>>& inputs) override {
//     //     return inputs * weight_ + bias_;
//     // } // 计算加权和：Z = X * W + B

//     // 反向传播：
//     // - 通用模式（非融合）：给定上游梯度 dL/dy，乘以 softmax 雅可比，得到 dL/dz
//     // - 融合模式（交叉熵+Softmax）：给定 target(one-hot) 作为占位输入，直接返回 dL/dz = (p - y) / N
//     Tensor<T> backward(const Tensor<T>& grad_output) override {
//         const Size N = grad_output.rows();
//         const Size C = grad_output.cols();
//         Tensor<T> grad_input = Tensor<T>::Create(T{0}, N, C);
//         if (fused_ce_backward_) {
//             // grad_output 在融合模式下传入的是 one-hot 标签 y
//             for (Size n = 0; n < N; ++n) {
//                 for (Size i = 0; i < C; ++i) {
//                     grad_input[{n,i}] = static_cast<T>((static_cast<double>(cached_output_[{n,i}]) - static_cast<double>(grad_output[{n,i}])) / static_cast<double>(N));
//                 }
//             }
//             return grad_input;
//         }
//         // 非融合：sdot = sum_j dL/dy_j * y_j，grad_in_i = y_i * (dL/dy_i - sdot)
//         for (Size n = 0; n < N; ++n) {
//             T sdot = T{0};
//             for (Size j = 0; j < C; ++j) sdot += grad_output[{n,j}] * cached_output_[{n,j}];
//             for (Size i = 0; i < C; ++i) {
//                 grad_input[{n,i}] = cached_output_[{n,i}] * (grad_output[{n,i}] - sdot);
//             }
//         }
//         return grad_input;
//     }

//     // 开关：启用/禁用 交叉熵融合反向
//     void setFusedCEBackward(bool fused) override { fused_ce_backward_ = fused; }
// #pragma endregion

// private:
// #pragma region 内部函数
//     // 初始化
//     void init() { }
// #pragma endregion

// };

// }