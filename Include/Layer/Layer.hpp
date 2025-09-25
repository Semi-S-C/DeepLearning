#pragma once

#include <string>
#include <unordered_map>
#include <functional>

#include "../Utils/Types.hpp"
#include "../Tensor/Tensor.hpp"

namespace SNN {

// 抽象层接口：保持最小实现，便于 LayerWithParam 等派生类扩展
template<typename T> class Layer {
// 类型别名
public:
    // using Creator = std::function<std::unique_ptr<Layer<T>>(const nlohmann::json&)>;
    using Creator = std::function<std::unique_ptr<Layer<T>>(const std::string&)>;
private:
    // 使用哈希表存储工厂构造函数
    static std::unordered_map<std::string, Creator> creators;
protected:
    std::string type_ = "";  // Layer 类型
    std::string name_ = "";  // Layer 名称
public:
#pragma region 构造和析构
    virtual ~Layer() = default; //提供虚析构函数，供子类实现自己的析构函数
#pragma endregion

#pragma region 属性接口
    // 获取 Layer 类型
    virtual std::string Type() const { return type_; }
    // 获取 Layer 名称
    virtual std::string Name() const { return name_; }
    // 是否为带参数层 Layer（默认无参数层返回 false）
    virtual bool hasParam() const { return false; }
#pragma endregion

#pragma region 功能接口
    // 初始化层间梯度。在训练过程中，每次迭代开始前，需要清除上一次迭代中累积的梯度，以避免梯度累积导致的错误。调用 zeroGrad() 可以确保每次迭代的梯度是新的，从而正确计算当前迭代的梯度
    virtual void zeroGradient() { }
    // 前向传播
    virtual std::shared_ptr<Tensor<T>> forward(const std::shared_ptr<Tensor<T>>& input) = 0;
    // 反向传播
    virtual std::shared_ptr<Tensor<T>> backward(const std::shared_ptr<Tensor<T>>& grad_output) = 0;

    // // 前向传播（单样本）
    // virtual Tensor<T> forward(const Tensor<T>& input) { return input.Clone(true); }
    // // 反向传播（单样本）
    // virtual Tensor<T> backward(const Tensor<T>& grad_output) { return grad_output.Clone(true); }

    // // 批量前向传播：注意：Tensor<T> 为不可拷贝类型，这里返回值应采用移动以避免拷贝
    // virtual std::vector<std::shared_ptr<Tensor<T>>> forward(const std::vector<std::shared_ptr<Tensor<T>>>& inputs) {
    //     Vec<Tensor<T>> outs; outs.reserve(inputs.size());
    //     for (const auto& x : inputs) outs.push_back(x.Clone(true));
    //     return outs; // RVO/move
    // }
    // // 批量反向传播：
    // virtual std::vector<std::shared_ptr<Tensor<T>>> backward(const std::vector<std::shared_ptr<Tensor<T>>>& grad_outputs) {
    //     Vec<Tensor<T>> outs; outs.reserve(grad_outputs.size());
    //     for (const auto& g : grad_outputs) outs.push_back(g.Clone(true));
    //     return outs; // RVO/move
    // }
    
    // // 前向传播（单样本）
    // virtual Tensor<T> forward(const Tensor<T>& input) { return input.Clone(true); }
    // // 反向传播（单样本）
    // virtual Tensor<T> backward(const Tensor<T>& grad_output) { return grad_output.Clone(true); }
    // // 批量前向传播：注意：Tensor<T> 为不可拷贝类型，这里返回值应采用移动以避免拷贝
    // virtual Vec<Tensor<T>> forward(const Vec<Tensor<T>>& inputs) {
    //     Vec<Tensor<T>> outs; outs.reserve(inputs.size());
    //     for (const auto& x : inputs) outs.push_back(x.Clone(true));
    //     return outs; // RVO/move
    // }
    // // 批量反向传播：
    // virtual Vec<Tensor<T>> backward(const Vec<Tensor<T>>& grad_outputs) {
    //     Vec<Tensor<T>> outs; outs.reserve(grad_outputs.size());
    //     for (const auto& g : grad_outputs) outs.push_back(g.Clone(true));
    //     return outs; // RVO/move
    // }



    // // 该函数用于根据学习率（lr）更新模型参数。在训练过程中，梯度计算完成后，通过 step() 函数根据梯度更新模型参数，以优化模型性能。step() 通常与 zeroGrad() 和 backward() 配合使用，完成一次完整的训练迭代
    // virtual void step(float /*lr*/) {}

    // // 为需要特殊处理的层（如 Softmax 与 CE 融合）预留的开关，默认无操作

    // // 该函数用于设置是否启用融合的交叉熵反向传播（Fused CE Backward）。在深度学习中，融合操作可以提高计算效率，减少冗余计算。该函数允许用户选择是否启用这种优化方式，从而在训练过程中根据需要调整模型的计算方式 
    // virtual void setFusedCEBackward(bool /*fused*/) {}

    // // —— 新增：用于全局梯度裁剪与权重衰减/优化器扩展的可选接口（默认空实现） ——
    // // 返回该层梯度的 L2 范数的平方，用于全局范数裁剪

    // // 该函数用于计算梯度的 L2 范数的平方。L2 范数是衡量梯度大小的一种方式，常用于正则化和梯度裁剪。该函数返回一个双精度浮点数，表示当前层梯度的 L2 范数的平方。默认实现返回 0.0，表示没有梯度或梯度为零
    // virtual double gradL2Norm2() const { return 0.0; }
    // // 按比例缩放该层的所有梯度（用于全局范数裁剪）

    // // 该函数用于按比例缩放梯度。在训练过程中，梯度裁剪是一种常见的技术，用于防止梯度爆炸。该函数允许用户根据给定的缩放因子调整梯度的大小，从而控制训练的稳定性
    // virtual void scaleGrads(float /*scale*/) {}

    // // 将权重衰减项累加到梯度中（例如对权重添加 wd * w）
    // // 该函数用于应用权重衰减（Weight Decay）。权重衰减是一种正则化方法，通过在损失函数中添加权重的 L2 范数项来防止模型过拟合。该函数允许用户指定权重衰减的系数，从而控制模型的复杂度
    // virtual void applyWeightDecay(float /*weight_decay*/) {}
    
    // // 新增：当学习率为0但希望仅对参数做衰减时调用（默认空实现）
    // // 该函数用于对参数进行衰减。与权重衰减类似，该函数允许用户对模型参数进行衰减，以防止模型过拟合或优化模型的性能。该函数的默认实现为空，表示没有进行任何操作
    // virtual void paramDecay(float /*decay*/) {}
#pragma endregion

#pragma region 读取保存
    // 保存检查点(快照)：（默认空实现，带参层按需覆盖）
    virtual void save(const std::string& filename) const {}
    // 加载检查点(快照)：（默认空实现，带参层按需覆盖）
    virtual void load(const std::string& filename) {}
#pragma endregion

};

// 无参数层基类
template<typename T> class LayerWithoutParam : public Layer<T> {
public:
    ~LayerWithoutParam() override = default;
    LayerWithoutParam() = default;
    explicit LayerWithoutParam(std::string name, std::string type) { this->name_ = std::move(name); this->type_ = std::move(type); }
    bool hasParam() const override { return false; }
};

// 具备参数的层基类（此处仅声明，具体实现由派生类完成）
template<typename T> class LayerWithParam : public Layer<T> {
protected:
    std::size_t inputSize_ = 0;
    std::size_t outputSize_ = 0;
public:
    ~LayerWithParam() override = default;
    LayerWithParam() = default;
    LayerWithParam(std::string name, std::string type, std::size_t inputSize, std::size_t outputSize) : inputSize_(inputSize), outputSize_(outputSize) { this->name_ = std::move(name); this->type_ = std::move(type); }
    bool hasParam() const override { return true; }
};


}