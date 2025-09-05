#pragma once

#include "../Tensor/Tensor.hpp"

namespace SNN {


template<typename T> class Loss {
public:
    // 计算批量损失值: [predictions 预测值矩阵 (batch_size × output_dim, CV_32F)] [targets 真实标签矩阵 (batch_size × output_dim, CV_32F)] [loss_type 损失函数类型] [return 平均损失值（标量）]
    static float compute(const std::shared_ptr<Tensor<T>>& batchPredict, const std::shared_ptr<Tensor<T>>& batchTarget, std::string lossType = "MSG") {
        // 输入验证
        // validate_inputs(predicts, targets);

        // switch (lossType) {
        // case "CROSS_ENTROPY":
        //     return compute_cross_entropy_loss(predicts, targets);
        // case "BINARY_CROSS_ENTROPY":
        //     return compute_binary_cross_entropy_loss(predicts, targets);
        // case "MEAN_SQUARED_ERROR":
        //     return compute_mse_loss(predicts, targets);
        // case "MEAN_ABSOLUTE_ERROR":
        //     return compute_mae_loss(predicts, targets);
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

    // /**
    //  * 计算批量损失值
    //  * @param predictions 预测值矩阵 (batch_size × output_dim, CV_32F)
    //  * @param targets 真实标签矩阵 (batch_size × output_dim, CV_32F)
    //  * @param loss_type 损失函数类型
    //  * @return 平均损失值（标量）
    //  */
    // static double compute_loss(const cv::Mat& predictions, const cv::Mat& targets, LossType loss_type) {
    //     // 输入验证
    //     validate_inputs(predictions, targets);

    //     switch (loss_type) {
    //     case LossType::CROSS_ENTROPY:
    //         return compute_cross_entropy_loss(predictions, targets);
    //     case LossType::BINARY_CROSS_ENTROPY:
    //         return compute_binary_cross_entropy_loss(predictions, targets);
    //     case LossType::MEAN_SQUARED_ERROR:
    //         return compute_mse_loss(predictions, targets);
    //     case LossType::MEAN_ABSOLUTE_ERROR:
    //         return compute_mae_loss(predictions, targets);
    //     default:
    //         throw std::invalid_argument("Unsupported loss type");
    //     }
    // }

    // // 计算批量损失值: [predictions 预测值矩阵 (batch_size × output_dim, CV_32F)] [targets 真实标签矩阵 (batch_size × output_dim, CV_32F)] [loss_type 损失函数类型] [return 平均损失值（标量）]
    // static float compute(const std::vector<std::shared_ptr<Tensor<T>>>& predicts, const std::vector<std::shared_ptr<Tensor<T>>>& targets, std::string lossType = "MSG") {
    //     // 输入验证
    //     validate_inputs(predicts, targets);

    //     // switch (lossType) {
    //     // case "CROSS_ENTROPY":
    //     //     return compute_cross_entropy_loss(predicts, targets);
    //     // case "BINARY_CROSS_ENTROPY":
    //     //     return compute_binary_cross_entropy_loss(predicts, targets);
    //     // case "MEAN_SQUARED_ERROR":
    //     //     return compute_mse_loss(predicts, targets);
    //     // case "MEAN_ABSOLUTE_ERROR":
    //     //     return compute_mae_loss(predicts, targets);
    //     // default:
    //     //     throw std::invalid_argument("Unsupported loss type");
    //     // }

    //     // const Size N = pred.rows();
    //     // const Size C = pred.cols();
    //     // double sum = 0.0;
    //     // for (Size n = 0; n < N; ++n) {
    //     //     for (Size c = 0; c < C; ++c) {
    //     //         double diff = static_cast<double>(pred[{n,c}] - target[{n,c}]);
    //     //         sum += diff * diff;
    //     //     }
    //     // }
    //     // return static_cast<float>(sum / static_cast<double>(N * C));
    // }

    static Tensor<T> gradient(const Tensor<T>& pred, const Tensor<T>& target) {
        const Size N = pred.rows();
        const Size C = pred.cols();
        Tensor<T> grad = Tensor<T>::Create(T{0}, N, C);
        const double inv = 2.0 / static_cast<double>(N * C);
        for (Size n = 0; n < N; ++n) {
            for (Size c = 0; c < C; ++c) {
                grad[{n,c}] = static_cast<T>(inv * static_cast<double>(pred[{n,c}] - target[{n,c}]));
            }
        }
        return grad;
    }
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