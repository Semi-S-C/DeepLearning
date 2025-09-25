#pragma once

#include <string>
#include <algorithm>
#include <stdexcept>

#include "Layer.hpp"
#include "../Tensor/Tensor.hpp"

namespace SNN {

using namespace std;

// 归一层 
template <typename T> class LayerReLU : public LayerWithoutParam<T> {
private:
    // Tensor<T> cached_input_; // 缓存前向输入用于反向传播中的门控
    // std::shared_ptr<Tensor<T>> cached_input_; // 缓存输入用于反向传播
    std::shared_ptr<Tensor<T>> cached_output_; // 缓存输出用于反向传播
public:
#pragma region 构造和析构
    // 析构函数
    ~LayerReLU() { }
    // 默认构造函数
    LayerReLU() { this->type_ = "ReLU"; }
    // 显示构造函数
    explicit LayerReLU(string name) : LayerWithoutParam<T>(name, "ReLU") { }


    // 移动构造和拷贝构造
    // 移动赋值和拷贝赋值
#pragma endregion

#pragma region 接口函数
    // 前向传播: 使用 ReLU 激活函数 output = input > 0 ? input : 0; 
    std::shared_ptr<Tensor<T>> forward(const std::shared_ptr<Tensor<T>>& input) override {         // 缓存输入数据，用于反向传播
        // 参数验证: 输入矩阵行数 应该等于 权重矩阵列数
        if (input->empty()) { throw std::runtime_error("Failure to forward: Input tensor is empty"); }
        // cached_input_ = input; // input.Clone(true);  // 缓存输入数据指针 用于 backward
        // cached_input_->summary();
        std::shared_ptr<Tensor<T>> output = std::make_shared<Tensor<T>>(input->Shape());
        T* psrc = input->data();
        T* pdst = output->data();
        for (size_t i = 0; i < input->size(); i++) {
           pdst[i] =  psrc[i] > 0 ?  psrc[i] : 0;
        }
        // output->summary();
        cached_output_ = output; // output.Clone(true);  // 缓存输出数据指针 用于 backward
        return output;
        // 注：使用ReLU激活函数进行前向传播时，应该缓存哪个数据作为反向传播时使用
        // 前向传播需要缓存什么? 有些框架也会缓存 ReLU 的输出 y，因为输出里 0 的位置和输入 x ≤ 0 的位置完全一致，所以两者都能作为 mask 用来计算反向传播。
     }
    // 反向传播：传入 grad_output [N,out]，返回 grad_input [N,in]，并累计 grad_weight/grad_bias
    std::shared_ptr<Tensor<T>> backward(const std::shared_ptr<Tensor<T>>& grad_output) override {         // 缓存输入数据，用于反向传播
        cached_output_->summary();
        // 计算 reLU 激活函数的梯度: ReLU的导数：x > 0 ? 1 : 0
        std::shared_ptr<Tensor<T>> grad = std::make_shared<Tensor<T>>(grad_output->rows(), grad_output->cols());
        for (size_t i = 0; i < cached_output_->rows(); ++i) {
            for (size_t j = 0; j < cached_output_->cols(); ++j) {
                if ((*cached_output_)[{i,j}] <= 0)
                    (*grad)[{i,j}] = 0;
                else
                    (*grad)[{i,j}] = (*grad_output)[{i,j}];
            }      
        }     
        return grad;
    }

    // // 前向传播  output = input > 0 ? input : 0; 
    // Tensor<T> forward(const Tensor<T>& input) override { 
    //     LOG(INFO) << "ReLU.forward: in shape=[" << input.rows() << "," << input.cols() << "] size=" << input.size();
    //     cached_input_ = input.Clone(true); // 缓存输入用于 backward 门控
    //     Tensor<T> output = input.Clone(false);
    //     CHECK_EQ(output.size(), input.size()) << "ReLU.forward: output size mismatch";
    //     for (size_t i = 0; i < input.size(); i++) { output[i] = std::max(T{0}, input[i]); }
    //     LOG(INFO) << "ReLU.forward: out shape=[" << output.rows() << "," << output.cols() << "] size=" << output.size();
    //     return output;
    // } 
    // // 反向传播：grad_input = grad_output * (last_input > 0 ? 1 : 0);  传入 grad_output，返回对输入的梯度grad_input: grad_in = grad_out ⊙ (x > 0 ? 1 : 0)（需要缓存 x 或 y 的掩码）
    // Tensor<T> backward(const Tensor<T>& grad_output) override {
    //     LOG(INFO) << "ReLU.backward: grad_out shape=[" << grad_output.rows() << "," << grad_output.cols() << "] size=" << grad_output.size();
    //     Tensor<T> grad_input = Tensor<T>::Create(static_cast<T>(0), grad_output.rows(), grad_output.cols());
    //     CHECK_EQ(grad_output.size(), cached_input_.size()) << "ReLU.backward: grad_output and cached_input size mismatch";
    //     for (size_t i = 0; i < grad_output.size(); i++) {
    //         grad_input[i] = (cached_input_[i] > static_cast<T>(0)) ? grad_output[i] : static_cast<T>(0);
    //     }
    //     LOG(INFO) << "ReLU.backward: grad_in shape=[" << grad_input.rows() << "," << grad_input.cols() << "] size=" << grad_input.size();
    //     return grad_input;
    // }
#pragma endregion

private:
#pragma region 内部函数
    // 初始化
    // void init() { }
#pragma endregion

};

}