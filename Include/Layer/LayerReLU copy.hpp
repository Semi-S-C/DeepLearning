// #pragma once

// #include <string>
// #include <algorithm>

// #include "Layer.hpp"
// #include "../Tensor/Tensor.hpp"

// namespace SNN {

// using namespace std;

// // 归一层 
// template <typename T> class LayerReLU : public LayerWithoutParam<T> {
// private:
//     Tensor<T> cached_input_; // 缓存前向输入用于反向传播中的门控
// public:
// #pragma region 构造和析构
//     // 析构函数
//     ~LayerReLU() { }
//     // 默认构造函数
//     LayerReLU() { this->type_ = "ReLU"; }
//     // 显示构造函数
//     explicit LayerReLU(string name) : LayerWithoutParam<T>(name, "ReLU") { }


//     // 移动构造和拷贝构造
//     // 移动赋值和拷贝赋值
// #pragma endregion

// #pragma region 接口函数
//     // 前向传播 返回预测的真实值
//     Tensor<T> forward(const Tensor<T>& input) override { 
//         LOG(INFO) << "ReLU.forward: in shape=[" << input.rows() << "," << input.cols() << "] size=" << input.size();
//         cached_input_ = input.Clone(true); // 缓存输入用于 backward 门控
//         Tensor<T> output = input.Clone(false);
//         CHECK_EQ(output.size(), input.size()) << "ReLU.forward: output size mismatch";
//         for (size_t i = 0; i < input.size(); i++) { output[i] = std::max(T{0}, input[i]); }
//         LOG(INFO) << "ReLU.forward: out shape=[" << output.rows() << "," << output.cols() << "] size=" << output.size();
//         return output;
//     } 
//     // 反向传播：传入 grad_output，返回对输入的梯度grad_input: grad_in = grad_out ⊙ (x > 0 ? 1 : 0)（需要缓存 x 或 y 的掩码）
//     Tensor<T> backward(const Tensor<T>& grad_output) override {
//         LOG(INFO) << "ReLU.backward: grad_out shape=[" << grad_output.rows() << "," << grad_output.cols() << "] size=" << grad_output.size();
//         Tensor<T> grad_input = Tensor<T>::Create(static_cast<T>(0), grad_output.rows(), grad_output.cols());
//         CHECK_EQ(grad_output.size(), cached_input_.size()) << "ReLU.backward: grad_output and cached_input size mismatch";
//         for (size_t i = 0; i < grad_output.size(); i++) {
//             grad_input[i] = (cached_input_[i] > static_cast<T>(0)) ? grad_output[i] : static_cast<T>(0);
//         }
//         LOG(INFO) << "ReLU.backward: grad_in shape=[" << grad_input.rows() << "," << grad_input.cols() << "] size=" << grad_input.size();
//         return grad_input;
//     }
// #pragma endregion

// private:
// #pragma region 内部函数
//     // 初始化
//     void init() { }
// #pragma endregion

// };

// }