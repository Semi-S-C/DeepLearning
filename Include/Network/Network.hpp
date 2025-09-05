#pragma once

// #include <cstdint>
#include <string>
#include <unordered_map>
#include <memory>

#include "../Utils/Types.hpp"
#include "../Tensor/Tensor.hpp"
#include "../Layer/Layer.hpp"
#include "../Dataset/Dataset.hpp"
#include "../Dataset/DatasetMnist.hpp"

namespace SNN {

// Network 基类:默认为顺序神经网络
// template<typename T, typename TLabel> 
template<typename T> class Network {
private:
protected:
    std::string type_ = "";  // Layer 类型
    std::string name_ = "";  // Layer 名称
    std::string loss_ = "";  // 损失函数
    std::string optimizer_ = "";  // 优化器
    size_t epochs_ = 32;      // 训练轮数
    size_t batchSize_ = 32;  // 批大小
    float learningRate_ = 0.001;  // 学习率
    Vec<std::unique_ptr<Layer<T>>> layers_; // Layer 集合
public:

#pragma region 构造和析构
    // 提供虚析构函数，供子类多态析构
    virtual ~Network() = default;
    // 显示构造函数
    explicit Network(std::string name, std::string type = "") : name_(name), type_(type) { }
#pragma endregion

#pragma region 属性函数
    // 获取 Network 类型
    virtual std::string Type() const { return type_; }
    // 获取 Network 名称
    virtual std::string Name() const { return name_; }
#pragma endregion

#pragma region 接口函数
    // 添加层
    virtual void addLayer(std::unique_ptr<Layer<T>> layer) { layers_.push_back(std::move(layer)); }
    // 设置参数: [loss: 损失函数()] [optimizer: 优化器()] [learningRate: 学习率]
    virtual void setParam(std::string loss, std::string optimizer, size_t batchSize = 32, float learningRate = 0.001f) { loss_ = loss; optimizer_ = optimizer; batchSize_ = batchSize; learningRate_ = learningRate; }
    
    // // 设置损失函数
    // virtual void setLoss(std::string loss) { loss_ = loss; }
    // // 设置优化器
    // virtual void setOptimizer(std::string optimizer) { loss_ = loss; }
    

    // 构建计算图
    // virtual void buildGraph() = 0;

    // // 前向传播: 模型推理
    // virtual Tensor<T> forward(Tensor<T>& input) = 0;
    // // 前向传播: 模型批量推理
    // virtual Vec<Tensor<T>> forward(Vec<Tensor<T>>& inputs) = 0;

    // // 反向传播: 计算梯度
    // virtual Tensor<T> backward(Tensor<T>& input) = 0;
    // // 反向传播: 计算批量梯度
    // virtual Vec<Tensor<T>> backward(Vec<Tensor<T>>& inputs) = 0;

    // 模型训练:返回损失和准确率
    // virtual std::pair<float,float> train(const std::shared_ptr<Tensor<T>>& input, const std::shared_ptr<Tensor<T>>& target) = 0;
    // virtual std::pair<float, float> train(Tensor<T>& input, Tensor<T>& target) = 0;
    
    // 模型批量训练:返回平均损失和准确率
    virtual std::pair<float, float> train(const std::vector<std::shared_ptr<Tensor<T>>>& inputs, const std::vector<std::shared_ptr<Tensor<T>>>& targets) = 0;
    // virtual std::pair<float, float> train(Vec<Tensor<T>>& inputs, Vec<Tensor<T>>& targets) = 0;

    // 模型评估
    // virtual float evaluate(const std::vector<std::shared_ptr<Tensor<T>>>& inputs, const std::vector<std::shared_ptr<Tensor<T>>>& targets) = 0;
    // virtual float evaluate(Vec<Tensor<T>>& inputs, Vec<Tensor<T>>& targets) = 0;

#pragma endregion

#pragma region 序列化函数
    // 加载模型
    virtual void load() { }
    // 保存模型
    virtual void save() { }
#pragma endregion

};




}