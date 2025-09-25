// #pragma once

// #include <string>

// #include "Layer.hpp"
// #include "../Tensor/Tensor.hpp"

// namespace SNN {

// using namespace std;

// // 归一层 
// // template<typename T, typename = std::enable_if_t<std::is_arithmetic<T>::value && !std::is_same<T,bool>::value>>
// template <typename T> class LayerNormal : public LayerWithoutParam<T> {
// private:
//     T norm_min{static_cast<T>(0)};      // 归一化下限值
//     T norm_max{static_cast<T>(1)};      // 归一化上限值
//     T cached_min_{static_cast<T>(0)};   // 缓存张量 Tensor 在归一化过程中的最小值，用于反向传播中的可逆操作
//     T cached_max_{static_cast<T>(1)};   // 缓存张量 Tensor 在归一化过程中的最大值，用于反向传播中的可逆操作
// public:
// #pragma region 构造和析构
//     // 析构函数
//     ~LayerNormal() { }
//     // 默认构造函数: 缺省归一化到[0,1]
//     LayerNormal() { this->type_ = "Normal"; norm_min = static_cast<T>(0); norm_max = static_cast<T>(1); }
//     // 显示构造函数(仅名称): 缺省归一化到[0,1]
//     explicit LayerNormal(string name) : LayerWithoutParam<T>(name, "Normal") { norm_min = static_cast<T>(0); norm_max = static_cast<T>(1); }
//     // 显示构造函数(名称+归一化范围)
//     LayerNormal(string name, T nmin, T nmax) : LayerWithoutParam<T>(name, "Normal"), norm_min(nmin), norm_max(nmax) { }
// #pragma endregion

// #pragma region 接口函数
//     // 前向传播: 按整张输入的[min,max]做min-max归一化到[norm_min,norm_max]
//     Tensor<T> forward(const Tensor<T>& input) override { 
//         auto minMax = input.minMax();
//         cached_min_ = minMax.first;
//         cached_max_ = minMax.second;
//         if (cached_min_ != cached_max_) {
//             T scale = (norm_max - norm_min) / (cached_max_ - cached_min_);
//             return (input - cached_min_) * scale + norm_min;
//         } else {
//             // 当 min_val == max_val 时，整张图像像素相同，直接输出常数张量（取norm_min更直观）
//             return Tensor<T>::Create(norm_min, input.Shape(), input.Device(), input.Layout());
//         }
//     } 

//     // 反向传播：近似视作 min/max 常量（停止梯度），dy/dx = (norm_max - norm_min) / (max - min)
//     Tensor<T> backward(const Tensor<T>& grad_output) override {
//         if (cached_min_ != cached_max_) {
//             T scale = (norm_max - norm_min) / (cached_max_ - cached_min_);
//             Tensor<T> grad_input = Tensor<T>::Create(static_cast<T>(0), grad_output.rows(), grad_output.cols());
//             for (Size i = 0; i < grad_output.size(); ++i) grad_input[i] = grad_output[i] * scale;
//             return grad_input;
//         } else {
//             // 常数映射，梯度为0
//             return Tensor<T>::Create(static_cast<T>(0), grad_output.rows(), grad_output.cols());
//         }
//     }
// #pragma endregion


// };


// }