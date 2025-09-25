#pragma once

#include <cmath>
#include <limits>
#include <string>
#include <stdexcept>

#include "../Tensor/Tensor.hpp"

namespace SNN {


template<typename T> class Loss {
public:
    enum class LossType {
        CROSS_ENTROPY,      // 交叉熵损失（多分类）
        BINARY_CROSS_ENTROPY, // 二元交叉熵损失
        MEAN_SQUARED_ERROR, // 均方误差损失
        MEAN_ABSOLUTE_ERROR // 平均绝对误差损失
    };

private:
// 数值稳定性常数: 大写Ε，小写ε,是希腊字母表中的第五个字母，其发音为英式/美式['epsəlɔn]
// 在数学中，EPSILON通常表示一个任意小的正数，用于描述极限、收敛性或误差范围。例如，在极限定义中，对于任意给定的正数ε，存在一个自然数N，使得当n大于N时，数列的项与极限值的差的绝对值小于ε 。在微积分中，它也用于ε-δ证明方法
// 在计算机科学中，EPSILON可能指代浮点运算中的最小误差阈值（如JavaScript中的Number.EPSILON），用于解决浮点数计算中的精度问题
static constexpr T EPSILON = T{1e-15};  // 避免 log(0)

public:
    // 前向计算：返回交叉熵损失 (标量), 和
    /**
     * 交叉熵损失计算
     * 数学公式：L = -1/N * Σᵢ Σⱼ yᵢⱼ * log(ŷᵢⱼ)
     * 其中：N=batch_size, yᵢⱼ=真实标签, ŷᵢⱼ=预测概率
     */
    static float compute_cross_entropy_loss(const std::shared_ptr<Tensor<T>>& batchPredictions, const std::shared_ptr<Tensor<T>>& batchTargets) {
        // 步骤1：数值稳定性处理 - 限制预测值范围(不能=0 或 =1)，避免后面计算对数时出现 log(0)=-∞ 或 log(1)=0 的情况
        Tensor<T> clip = Tensor<T>::clipToBounds(*batchPredictions, EPSILON, T{1.0} - EPSILON);
        // 步骤2：计算对数概率
        Tensor<T> log = Tensor<T>::log(clip);
        // 步骤3：逐元素相乘：yᵢⱼ * log(ŷᵢⱼ)
        Tensor<T> mult = (*batchTargets) * log;// Tensor<T>::mult(*batchTargets, log);
        // 步骤4：求和, 计算张量中所有元素值的和: ∑ylogp
        T sum = Tensor<T>::sum(mult);
        // 步骤5：取负值并计算平均损失，取负并平均，相当于求：−(1/N * ∑ylogp)
        T loss = -sum;
        int batch_size = batchPredictions->rows();
        return ((float)loss) / batch_size;

        // 上面的代码和下面的代码是相同效果，都是求前向传播过程中的交叉熵损失L，只是 实现方式不同，所以看起来差别比较大。
        // 方法二：
        // // 前向计算：返回交叉熵损失 (标量)
        // static float compute(const Tensor<T>& prob, const Tensor<T>& target) {
        //     const Size N = prob.rows();  // 样本数
        //     const Size C = prob.cols();  // 类别数
        //     // const double eps = 1e-12;    // 避免 log(0)
        //     double sum = 0.0;            // 累积损失
        //     bool has_abnormal_prob = false; 
        //     // 遍历每个样本和类别
        //     for (Size n = 0; n < N; ++n) {
        //         for (Size c = 0; c < C; ++c) {
        //             const double y = static_cast<double>(target[{n,c}]);
        //             // 交叉熵里只有 y=1 的项会被选中
        //             if (y > 0.0) {
        //                 const double p_raw = static_cast<double>(prob[{n,c}]);
        //                 // 检测异常概率（<=0, >1, NaN/Inf）
        //                 if (p_raw <= 0.0 || p_raw > 1.0 || !std::isfinite(p_raw)) {
        //                     has_abnormal_prob = true;
        //                 }
        //                 // 防止 p=0 导致 log(0)，取 max(p, eps)
        //                 const double p = std::max(EPSILON, p_raw);
        //                 // 累加 -log(p)，对应公式： -log(p_y)
        //                 sum += - std::log(p);
        //             }
        //         }
        //     }
        //     // 如果检测到异常概率，打印告警（但不中断）
        //     if (has_abnormal_prob) {
        //         std::cerr << "[Warning] CrossEntropy: Detected abnormal probabilities "
        //                      "(<=0, >1, or non-finite)" << std::endl;
        //     }
        //     // 平均化（除以 batch size）
        //     const double result = sum / static_cast<double>(N);
        //     // 检查结果是否有限
        //     if (!std::isfinite(result)) {
        //         std::cerr << "[Warning] CrossEntropy loss is non-finite: " << result << std::endl;
        //     }
        //     return static_cast<float>(result);
        // }
    }

    // 计算批量损失值: [predictions 预测值矩阵 (batch_size × output_dim, CV_32F)] [targets 真实标签矩阵 (batch_size × output_dim, CV_32F)] [loss_type 损失函数类型] [return 平均损失值（标量）]
    static float compute(const std::shared_ptr<Tensor<T>>& batchPredictions, const std::shared_ptr<Tensor<T>>& batchTargets, std::string lossType) {
        // 输入验证
        // validate_inputs(predicts, targets);

        if (lossType == "CE") return compute_cross_entropy_loss(batchPredictions, batchTargets);    // CROSS_ENTROPY
        // else if (lossType == "MSE") return compute_mse_loss(batchPredictions, batchTargets);
        else { throw std::invalid_argument("Unsupported loss type: " + lossType);}
        // switch (lossType) {
        // case "CE": //"CROSS_ENTROPY":
        //     return compute_cross_entropy_loss(batchPredictions, batchTargets);
        // // case "BINARY_CROSS_ENTROPY":
        // //     return compute_binary_cross_entropy_loss(predicts, targets);
        // // case "MSE": //"MEAN_SQUARED_ERROR":
        // //     return compute_mse_loss(predicts, targets);
        // // case "MEAN_ABSOLUTE_ERROR":
        // //     return compute_mae_loss(predicts, targets);
        // default:
        //     throw std::invalid_argument("Unsupported loss type");
        // }

        // const Size N = pred.rows();
        // const Size C = pred.cols();
        // double sum = 0.0;
        // for (Size n = 0; n < N; ++n) {
        //     for (Size c = 0; c < C; ++c) {
        //         double diff = static_cast<double>(pred[{n,c}] - target[{n,c}]);
        //         sum += diff * diff;
        //     }
        // }
        // return static_cast<float>(sum / static_cast<double>(N * C));
        return 0.0f;
    }

    // 反向计算：计算交叉熵损失对预测概率 p 的梯度计算 ∂L/∂p = -(1/N) * (y / p), 返回损失对预测概率的梯度 (∂L/∂p)
    static std::shared_ptr<Tensor<T>> gradient(const std::shared_ptr<Tensor<T>>& batchPredictions, const std::shared_ptr<Tensor<T>>& batchTargets) {
        const Size N = batchPredictions->rows();  // 样本数
        const Size C = batchPredictions->cols();  // 类别数
        // Tensor<T> grad = Tensor<T>::Create(T{0}, N, C);  // 初始化梯度张量
        // std::shared_ptr<Tensor<T>> grad = std::make_shared<Tensor<T>>(T{0}, N, C);  // 初始化梯度张量
        std::shared_ptr<Tensor<T>> grad = std::make_shared<Tensor<T>>(N, C);  // 初始化梯度张量
        grad->initData(T{0});
        // 遍历每个样本和类别
        for (Size n = 0; n < N; ++n) {
            // 遍历当前样本的每个类别(只有真实标签类别=1，其余=0)，计算交叉熵损失，
            for (Size c = 0; c < C; ++c) {
                const float y = static_cast<float>((*batchTargets)[{n,c}]);  // 真实标签 (one-hot)：target[{n,c}] 只有两种取值 0 或 1，1 → 表示该样本属于这个类别，0 → 表示该样本不属于这个类别
                const float p_raw = static_cast<float>((*batchPredictions)[{n,c}]);  // 预测概率
                const float p = std::max(static_cast<float>(EPSILON), p_raw);  // 避免预测值 = 0
                // 交叉熵损失公式是：L=-(1/N * ∑_(n=1) ∑_(c=1) * y_nc * log(p_nc))
                // y_nc 是 one-hot 标签（0 或 1）, p_nc 是模型预测的概率
                // 因为只有真实类别那一项 y_nc = 1,其余类别 y_nc = 0，所以公式简化为：L=-(1/N * ∑_(n=1) * log(p—_n,true class​))
                // 换句话说：交叉熵只惩罚真实类别的预测概率.
                // 上面三行代码举例说明：假设有 1 个样本，真实类别是 “狗 (class=1)”，标签 one-hot：y=[0,1,0]
                // 模型预测概率：p=[0.2,0.7,0.1]
                // 交叉熵损失：L=−(y0​logp0 ​+ y1​logp1 ​+ y2​logp2​)=−(0⋅log0.2 + 1⋅log0.7 + 0⋅log0.1)=−log(0.7)
                // 因此交叉熵损失它实际上只看真实类别（狗）的预测概率。这就是为什么有的代码是这样写: if (y > 0.0) { ... } // 交叉熵里只有 y=1 的项会被选中
                // 但是，这里是反向传播，求的是 损失函数对输入（预测概率）的偏导数(即梯度)： ∂L/∂p_nc = -(1 / N * y_nc / p_nc)
                // 所以你看到 gradient(...) 里面没有求和、没有 log，因为它不是在算 L，而是直接在用公式求梯度
                // 为什么要分开？
                // 这是典型的 模块化设计 思路：
                // compute(...) → 用在 forward 阶段，返回一个标量 loss，训练日志里要打印它。
                // gradient(...) → 用在 backward 阶段，返回一个 tensor，作为链式法则的输入。
                // 这样做的好处是：
                // 清晰分工：forward 算 loss，backward 算梯度。
                // 框架解耦：loss 模块可以和 optimizer、backprop 逻辑独立组合。
                // 符合深度学习框架的习惯（比如 PyTorch 的 CrossEntropyLoss 也能分别拿 loss 值和梯度）。
                
                // 公式： ∂L/∂p = -(y / p) / N  是从交叉熵损失对概率的导数推出来的，之所以“真实值除以预测值”，就是因为 log(p) 的导数是 1/p
                const float grad_val = - (y / p) / static_cast<float>(N); // 真实值 除以 预测值 再除以 batch size，做平均

                // 检查梯度是否有限
                if (!std::isfinite(grad_val)) {
                    std::cerr << "[Warning] CrossEntropy gradient is non-finite at ("
                              << n << "," << c << "): " << grad_val << std::endl;
                    (*grad)[{n,c}] = T{0};  // 遇到 NaN/Inf 时置 0，避免传播
                } else {
                    (*grad)[{n,c}] = static_cast<T>(grad_val);
                }
            }
        }
        return grad;
    }

    // 反向计算：计算交叉熵损失对预测概率 p 的梯度计算 ∂L/∂p = -(1/N) * (y / p), 返回损失对预测概率的梯度 (∂L/∂p)
    static std::shared_ptr<Tensor<T>> gradient(const std::shared_ptr<Tensor<T>>& batchPredictions, const std::shared_ptr<Tensor<T>>& batchTargets, const std::string lossType, const std::string lastLayerType) { // isUseCEAndLastSoftmax = false) {
        assert(batchPredictions->Shape() == batchTargets->Shape());
        auto grad = std::make_shared<Tensor<T>>(batchPredictions->Shape());

        if (lossType == "CE") {
            if (lastLayerType == "Softmax"){
                // 假设使用交叉熵损失函数 CrossEntropyLoss ，且最后一层是 Softmax 激活函数，对于 softmax 层的梯度计算公式可以简化成：∂L/∂z = y^−y (y^为预测值，y为真实值,即预测概率减去真实标签 one-hot 向量)，完全没必要再对 Softmax 调 `backward`，因为 Loss 的梯度已经把 Softmax 的导数合并进去了
                // Softmax + CrossEntropy 简化公式: ∂L/∂z = y^−y / N
                 (*grad) = (*batchPredictions - *batchTargets) / grad->rows();
                //  (*grad) = ( (*batchPredictions) - (*batchTargets) );
                //  grad->summary();
                //  (*grad) =  (*grad) / grad->size();
                //  grad->summary();

                // for (size_t i = 0; i < grad->size(); i++) {
                //     (*grad)[i] = (*batchPredictions)[i] - (*batchTargets)[i];
                // }
            } else {
                // 交叉熵，但没有 Softmax（比如二分类 + Sigmoid）
                for (size_t i = 0; i < grad->size(); i++) {
                    // 注意这里假设 batchPredictions 已经是 Sigmoid 输出
                    (*grad)[i] = (*batchPredictions)[i] - (*batchTargets)[i];
                }
            }   
        }  
        else if (lossType == "MSE") {
            // 均方误差
            for (size_t i = 0; i < grad->size(); i++) {
                (*grad)[i] = 2.0 * ((*batchPredictions)[i] - (*batchTargets)[i]) / static_cast<T>(grad->size());
            }
        } 
        else { throw std::runtime_error("Loss::gradient: unsupported loss type!"); }
        return grad;
    }

    // static Tensor<T> gradient(const Tensor<T>& batchPredictions, const Tensor<T>& batchTargets, bool isUseCEAndLastSoftmax = false) {
    //     // 预测值和目标值必须形状一致
    //     assert(batchPredictions->Shape() == batchTargets->Shape());
    //     // 假设 `batchPredictions` 已经是 Softmax 的输出（即概率分布），那么梯度就是： 直接计算梯度：y_hat - y
    //     auto grad = std::make_shared<Tensor<T>>(batchPredictions->Shape());
    //     for (size_t i = 0; i < grad->size(); i++) {
    //         (*grad)[i] = (*batchPredictions)[i] - (*batchTargets)[i];
    //     }
    //     return grad;
    // }

    // static Tensor<T> gradient(const Tensor<T>& pred, const Tensor<T>& target, bool isUseCEAndLastSoftmax = false) {
    //     const Size N = pred.rows();
    //     const Size C = pred.cols();
    //     Tensor<T> grad = Tensor<T>::Create(T{0}, N, C);
    //     const double inv = 2.0 / static_cast<double>(N * C);
    //     for (Size n = 0; n < N; ++n) {
    //         for (Size c = 0; c < C; ++c) {
    //             grad[{n,c}] = static_cast<T>(inv * static_cast<double>(pred[{n,c}] - target[{n,c}]));
    //         }
    //     }
    //     return grad;
    // }
};

// template<typename T> class LossMSE {

//     static float compute(const Tensor<T>& pred, const Tensor<T>& target) {
//         const Size N = pred.rows();
//         const Size C = pred.cols();
//         double sum = 0.0;
//         for (Size n = 0; n < N; ++n) {
//             for (Size c = 0; c < C; ++c) {
//                 double diff = static_cast<double>(pred[{n,c}] - target[{n,c}]);
//                 sum += diff * diff;
//             }
//         }
//         return static_cast<float>(sum / static_cast<double>(N * C));
//     }
//     static Tensor<T> gradient(const Tensor<T>& pred, const Tensor<T>& target) {
//         const Size N = pred.rows();
//         const Size C = pred.cols();
//         Tensor<T> grad = Tensor<T>::Create(T{0}, N, C);
//         const double inv = 2.0 / static_cast<double>(N * C);
//         for (Size n = 0; n < N; ++n) {
//             for (Size c = 0; c < C; ++c) {
//                 grad[{n,c}] = static_cast<T>(inv * static_cast<double>(pred[{n,c}] - target[{n,c}]));
//             }
//         }
//         return grad;
//     }
// };

}