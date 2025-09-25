#pragma once

#include <memory>
#include <cmath>
#include <limits>
#include <string>
#include <stdexcept>

#include "../Layer/Layer.hpp"

namespace SNN {

// 统一的优化器抽象：最小可用版本
// 用法：
//  - 在 NetworkSequential 中通过 setOptimizer(std::make_unique<OptimizerSGD<T>>(/*...*/)) 注入
//  - 调用 step(layers, learningRate) 即可由层内实现完成实际的参数更新

// 优化器基类
template<typename T> class Optimizer {
private:
    float learningRate_;
public:
    virtual ~Optimizer() = default;
    Optimizer(float learningRate = 0.001) : learningRate_(learningRate) {}
    // 用于执行参数更新（如梯度下降、Adam、RMSprop 等）: [layers: 指向模型层的指针列表] [learningRate: 学习率]
    // virtual void update(Vec<std::unique_ptr<Layer<T>>>& layers) = 0;
    // 初始化梯度
    static void zeroGradient(const Vec<std::unique_ptr<Layer<T>>>& layers) {
        for (auto& layer : layers) {
            if (layer->hasParam()) {
                layer->zeroGradient();
            }
        }
    }
    // 计算批量损失值: [predictions 预测值矩阵 (batch_size × output_dim, CV_32F)] [targets 真实标签矩阵 (batch_size × output_dim, CV_32F)] [loss_type 损失函数类型] [return 平均损失值（标量）]
    static void update(const Vec<std::unique_ptr<Layer<T>>>& layers, float learningRate = 0.001, std::string optimizerType = "SGD") {
        // 输入验证

        if (optimizerType == "SGD") return updataSGD(layers, learningRate);    // 梯度下降优化器
        // else if (lossType == "MSE") return compute_mse_loss(batchPredictions, batchTargets);
        else { throw std::invalid_argument("Unsupported optimizer type: " + optimizerType);}

    }
private:
    static void updataSGD(const Vec<std::unique_ptr<Layer<T>>>& layers, float learningRate) {
        for (auto& layer : layers) {
            if (layer->hasParam()) {
                // layer->compute_gradients();
                // layer->update(this->learningRate_);
            }
        }
    }
};

// 梯度下降优化器 ：是最基础的优化器，通过梯度方向更新参数
template<typename T> class OptimizerSGD final : public Optimizer<T> {
public:
    OptimizerSGD(float learningRate = 0.001) : Optimizer<T>(learningRate) {}
    void update(std::vector<std::unique_ptr<Layer<T>>>& layers) override {
        for (auto& layer : layers) {
            if (layer->hasParam()) {
                // layer->compute_gradients();
                // layer->update(this->learningRate_);
            }
        }
    }
    // void update(std::vector<float>& params, const std::vector<float>& grads) {
    //     for (size_t i = 0; i < params.size(); ++i) {
    //         params[i] -= learning_rate * grads[i];
    //     }
    // }

};

// Momentum 优化器：使用层内的动量状态
template<typename T> class OptimizerMomentum final : public Optimizer<T> {
private:
    float beta_ = 0.9f;
public:
    explicit OptimizerMomentum(float learningRate = 0.001, float beta = 0.9f) : Optimizer<T>(learningRate), beta_(beta) {}
    void update(Vec<std::unique_ptr<Layer<T>>>& layers) override {
        // for (auto& layer : layers) if (layer->hasParam()) layer->stepMomentum(this->learningRate_, beta_);
    }
};

// RMSProp 优化器：通过梯度平方的移动平均来调整学习率，适用于非平稳目标
template<typename T> class OptimizerRMSProp final : public Optimizer<T> {
private:
    float decay_ = 0.9f;
    float epsilon_ = 1e-8f;
public:
    OptimizerRMSProp(float learningRate = 0.001, float decay = 0.9f, float epsilon = 1e-8f) : Optimizer<T>(learningRate), decay_(decay), epsilon_(epsilon) {}
    void update(Vec<std::unique_ptr<Layer<T>>>& layers) override {
        // for (auto& layer : layers) if (layer->hasParam()) layer->stepRMSProp(this->learningRate_, decay_, epsilon_);
    }
 
    // void update(std::vector<float>& params, const std::vector<float>& grads) {
    //     for (size_t i = 0; i < params.size(); ++i) {
    //         // RMSProp 的更新公式
    //         float grad_squared = grads[i] * grads[i];
    //         // 这里简化了实现，实际中可能需要使用指数移动平均
    //         // 但为了简化，我们直接使用当前梯度的平方
    //         params[i] -= learning_rate * grads[i] / (std::sqrt(grad_squared + epsilon));
    //     }
    // }
};

// Adam 优化器：使用层内的一阶/二阶矩与时间步状态, 结合了动量和自适应学习率，是目前最常用的优化器之一
template<typename T> class OptimizerAdam final : public Optimizer<T> {
private:
    float beta1_ = 0.9f;    // β1
    float beta2_ = 0.999f;  // β2
    float epsilon_   = 1e-8f;   // epsilon
    int t_ = 0;
    // 存储对应 layers 里的参数
    std::vector<Tensor<T>> m_weight_, v_weight_;    // 存储对应 Layer 权重动量的一阶矩和二阶矩
    std::vector<Tensor<T>> m_bias_, v_bias_;        // 存储对应 Layer 偏置动量的一阶矩和二阶矩
public:
    OptimizerAdam(float learningRate = 0.001, float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f) : Optimizer<T>(learningRate), beta1_(beta1), beta2_(beta2), epsilon_(epsilon), t_(0) {}

    void init_states(const std::vector<Layer<T>>& layers) {
        for (auto& layer : layers) {
            if (layer->hasParam()) {
                m_weight_.push_back(Tensor::zeros_like(layer.weight));
                v_weight_.push_back(Tensor::zeros_like(layer.weight));
                m_bias_.push_back(Tensor::zeros_like(layer.bias));
                v_bias_.push_back(Tensor::zeros_like(layer.bias)); 
            }
        }
    }
    // 
    void update(Vec<std::unique_ptr<Layer<T>>>& layers, float learningRate) override {
        // if (m_w.empty()) init_states(layers); // 懒初始化

        t_++;   // 时间步
        for (size_t i = 0; i < layers.size(); i++) {
            auto& layer = layers[i];

            // 更新一阶矩
            m_weight_[i] = beta1_ * m_weight_[i] + (1 - beta1_) * layer.grad_weight;
            m_bias_[i] = beta1_ * m_bias_[i] + (1 - beta1_) * layer.grad_bias;

            // 更新二阶矩
            v_weight_[i] = beta2_ * v_weight_[i] + (1 - beta2_) * (layer.grad_weight * layer.grad_weight);
            v_bias_[i] = beta2_ * v_bias_[i] + (1 - beta2_) * (layer.grad_bias * layer.grad_bias);

            // 偏差修正
            auto m_weight_hat = m_weight_[i] / (1 - std::pow(beta1_, t_));
            auto v_weight_hat = v_weight_[i] / (1 - std::pow(beta2_, t_));
            auto m_bias_hat = m_bias_[i] / (1 - std::pow(beta1_, t_));
            auto v_bias_hat = v_bias_[i] / (1 - std::pow(beta2_, t_));

            // 参数更新
            layer.weight -= learningRate * m_weight_hat / (v_weight_hat.sqrt() + epsilon_);
            layer.bias   -= learningRate * m_bias_hat / (v_bias_hat.sqrt() + epsilon_);
        }
    }

    void update(Vec<std::unique_ptr<Layer<T>>>& layers) override {
        // if (m_w.empty()) init_states(layers); // 懒初始化

        for (auto& layer : layers) {
            if (layer->hasParam()) {
                // layer->stepAdam(this->learningRate_, beta1_, beta2_, eps_);

                // 更新一阶矩
                m_weight_[i] = beta1 * m_weight_[i] + (1 - beta1) * layer.grad_weight;
                m_bias_[i] = beta1 * m_bias_[i] + (1 - beta1) * layer.grad_bias;

                // 更新二阶矩
                v_weight_[i] = beta2 * v_weight_[i] + (1 - beta2) * (layer.grad_weight * layer.grad_weight);
                v_bias_[i] = beta2 * v_bias_[i] + (1 - beta2) * (layer.grad_bias * layer.grad_bias);

                // 偏差修正
                auto m_weight__hat = m_weight_[i] / (1 - std::pow(beta1, t));
                auto v_weight__hat = v_weight_[i] / (1 - std::pow(beta2, t));
                auto m_bias__hat = m_bias_[i] / (1 - std::pow(beta1, t));
                auto v_bias__hat = v_bias_[i] / (1 - std::pow(beta2, t));

                // 参数更新
                layer.weight -= learningRate * m_w_hat / (v_w_hat.sqrt() + epsilon);
                layer.bias   -= learningRate * m_b_hat / (v_b_hat.sqrt() + epsilon);
            }
        }
    }
public:




};



}



/* 优化器：使用示例
#include <iostream>
#include <vector>

int main() {
    // 示例参数和梯度
    std::vector<float> params = {1.0, 2.0};
    std::vector<float> grads = {0.5, 0.3};

    // 创建优化器
    SGD sgd(0.1);
    RMSProp rmsprop(0.001, 0.9, 1e-8);
    Adam adam(0.001, 0.9, 0.999, 1e-8);

    // 更新参数
    sgd.update(params, grads);
    std::cout << "SGD: " << params[0] << ", " << params[1] << std::endl;

    rmsprop.update(params, grads);
    std::cout << "RMSProp: " << params[0] << ", " << params[1] << std::endl;

    adam.update(params, grads);
    std::cout << "Adam: " << params[0] << ", " << params[1] << std::endl;

    return 0;
}

*/