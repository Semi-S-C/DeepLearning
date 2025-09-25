// #pragma once

// #include <string>
// #include <stdexcept>

// #include "../Tensor/Tensor.hpp"

// namespace SNN {


// template<typename T> class Loss {
// public:
//     enum class LossType {
//         CROSS_ENTROPY,      // 交叉熵损失（多分类）
//         BINARY_CROSS_ENTROPY, // 二元交叉熵损失
//         MEAN_SQUARED_ERROR, // 均方误差损失
//         MEAN_ABSOLUTE_ERROR // 平均绝对误差损失
//     };

// private:
//     static constexpr T EPSILON = T{1e-15}; // 数值稳定性常数

// public:
//     // 计算批量损失值: [predictions 预测值矩阵 (batch_size × output_dim, CV_32F)] [targets 真实标签矩阵 (batch_size × output_dim, CV_32F)] [loss_type 损失函数类型] [return 平均损失值（标量）]
//     static float compute(const std::shared_ptr<Tensor<T>>& batchPredictions, const std::shared_ptr<Tensor<T>>& batchTargets, std::string lossType) {
//         // 输入验证
//         // validate_inputs(predicts, targets);

//         if (lossType == "CE") return compute_cross_entropy_loss(batchPredictions, batchTargets);
//         // else if (lossType == "CE") return compute_cross_entropy_loss(batchPredictions, batchTargets);
//         else { throw std::invalid_argument("Unsupported loss type: " + lossType);}
//         // switch (lossType) {
//         // case "CE": //"CROSS_ENTROPY":
//         //     return compute_cross_entropy_loss(batchPredictions, batchTargets);
//         // // case "BINARY_CROSS_ENTROPY":
//         // //     return compute_binary_cross_entropy_loss(predicts, targets);
//         // // case "MSE": //"MEAN_SQUARED_ERROR":
//         // //     return compute_mse_loss(predicts, targets);
//         // // case "MEAN_ABSOLUTE_ERROR":
//         // //     return compute_mae_loss(predicts, targets);
//         // default:
//         //     throw std::invalid_argument("Unsupported loss type");
//         // }

//         // const Size N = pred.rows();
//         // const Size C = pred.cols();
//         // double sum = 0.0;
//         // for (Size n = 0; n < N; ++n) {
//         //     for (Size c = 0; c < C; ++c) {
//         //         double diff = static_cast<double>(pred[{n,c}] - target[{n,c}]);
//         //         sum += diff * diff;
//         //     }
//         // }
//         // return static_cast<float>(sum / static_cast<double>(N * C));
//         return 0.0f;
//     }

// private:
//     /**
//      * 交叉熵损失计算
//      * 数学公式：L = -1/N * Σᵢ Σⱼ yᵢⱼ * log(ŷᵢⱼ)
//      * 其中：N=batch_size, yᵢⱼ=真实标签, ŷᵢⱼ=预测概率
//      */
//     static float compute_cross_entropy_loss(const std::shared_ptr<Tensor<T>>& batchPredictions, const std::shared_ptr<Tensor<T>>& batchTargets) {
//         // 步骤1：数值稳定性处理 - 限制预测值范围(不能=0 或 =1)，防止后面计算对数时数值溢出.例如 log(0) -> -∞ , log(1) = 0
//         Tensor<T> clip = Tensor<T>::clipToBounds(*batchPredictions, EPSILON, T{1.0} - EPSILON);
//         // 步骤2：计算对数概率
//         Tensor<T> log = Tensor<T>::log(clip);
//         // 步骤3：逐元素相乘：yᵢⱼ * log(ŷᵢⱼ)
//         Tensor<T> mult = (*batchTargets) * log;// Tensor<T>::mult(*batchTargets, log);
//         // 步骤4：求和并取负值, 计算张量中所有元素值的和
//         T sum = Tensor<T>::sum(mult);
//         T loss = -sum;
//         // 步骤5：返回平均损失
//         int batch_size = batchPredictions->rows();
//         return ((float)loss) / batch_size;
//     }
//     // static double compute_cross_entropy_loss(const cv::Mat& predictions,
//     //     const cv::Mat& targets) {
//     //     // 步骤1：数值稳定性处理 - 限制预测值范围(不能=0 或 =1)，防止后面计算对数时数值溢出.例如 log(0) -> -∞ , log(1) = 0
//     //     Tensor<T> clip = Tensor<T>::clipToBounds(predictions, EPSILON, T{1.0} - EPSILON);
//     //     // 步骤2：计算对数概率

//     //     // cv::Mat stable_preds;
//     //     // cv::max(predictions, EPSILON, stable_preds);        // 下界限制
//     //     // cv::min(stable_preds, 1.0 - EPSILON, stable_preds); // 上界限制

//     //     // 步骤2：计算对数概率
//     //     cv::Mat log_preds;
//     //     cv::log(stable_preds, log_preds);

//     //     // 步骤3：逐元素相乘：yᵢⱼ * log(ŷᵢⱼ)
//     //     cv::Mat element_losses;
//     //     cv::multiply(targets, log_preds, element_losses);

//     //     // 步骤4：求和并取负值
//     //     cv::Scalar total_loss = cv::sum(element_losses);
//     //     double loss = -total_loss[0];

//     //     return loss;//返回总损失

//     //     // 步骤5：计算平均损失
//     //     int batch_size = predictions.rows;
//     //     return loss / batch_size;
//     // }
//     // /**
//     //  * 计算批量损失值
//     //  * @param predictions 预测值矩阵 (batch_size × output_dim, CV_32F)
//     //  * @param targets 真实标签矩阵 (batch_size × output_dim, CV_32F)
//     //  * @param loss_type 损失函数类型
//     //  * @return 平均损失值（标量）
//     //  */
//     // static double compute_loss(const cv::Mat& predictions, const cv::Mat& targets, LossType loss_type) {
//     //     // 输入验证
//     //     validate_inputs(predictions, targets);

//     //     switch (loss_type) {
//     //     case LossType::CROSS_ENTROPY:
//     //         return compute_cross_entropy_loss(predictions, targets);
//     //     case LossType::BINARY_CROSS_ENTROPY:
//     //         return compute_binary_cross_entropy_loss(predictions, targets);
//     //     case LossType::MEAN_SQUARED_ERROR:
//     //         return compute_mse_loss(predictions, targets);
//     //     case LossType::MEAN_ABSOLUTE_ERROR:
//     //         return compute_mae_loss(predictions, targets);
//     //     default:
//     //         throw std::invalid_argument("Unsupported loss type");
//     //     }
//     // }

//     // // 计算批量损失值: [predictions 预测值矩阵 (batch_size × output_dim, CV_32F)] [targets 真实标签矩阵 (batch_size × output_dim, CV_32F)] [loss_type 损失函数类型] [return 平均损失值（标量）]
//     // static float compute(const std::vector<std::shared_ptr<Tensor<T>>>& predicts, const std::vector<std::shared_ptr<Tensor<T>>>& targets, std::string lossType = "MSG") {
//     //     // 输入验证
//     //     validate_inputs(predicts, targets);

//     //     // switch (lossType) {
//     //     // case "CROSS_ENTROPY":
//     //     //     return compute_cross_entropy_loss(predicts, targets);
//     //     // case "BINARY_CROSS_ENTROPY":
//     //     //     return compute_binary_cross_entropy_loss(predicts, targets);
//     //     // case "MEAN_SQUARED_ERROR":
//     //     //     return compute_mse_loss(predicts, targets);
//     //     // case "MEAN_ABSOLUTE_ERROR":
//     //     //     return compute_mae_loss(predicts, targets);
//     //     // default:
//     //     //     throw std::invalid_argument("Unsupported loss type");
//     //     // }

//     //     // const Size N = pred.rows();
//     //     // const Size C = pred.cols();
//     //     // double sum = 0.0;
//     //     // for (Size n = 0; n < N; ++n) {
//     //     //     for (Size c = 0; c < C; ++c) {
//     //     //         double diff = static_cast<double>(pred[{n,c}] - target[{n,c}]);
//     //     //         sum += diff * diff;
//     //     //     }
//     //     // }
//     //     // return static_cast<float>(sum / static_cast<double>(N * C));
//     // }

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

// // template<typename T> class LossMSE {

// //     static float compute(const Tensor<T>& pred, const Tensor<T>& target) {
// //         const Size N = pred.rows();
// //         const Size C = pred.cols();
// //         double sum = 0.0;
// //         for (Size n = 0; n < N; ++n) {
// //             for (Size c = 0; c < C; ++c) {
// //                 double diff = static_cast<double>(pred[{n,c}] - target[{n,c}]);
// //                 sum += diff * diff;
// //             }
// //         }
// //         return static_cast<float>(sum / static_cast<double>(N * C));
// //     }
// //     static Tensor<T> gradient(const Tensor<T>& pred, const Tensor<T>& target) {
// //         const Size N = pred.rows();
// //         const Size C = pred.cols();
// //         Tensor<T> grad = Tensor<T>::Create(T{0}, N, C);
// //         const double inv = 2.0 / static_cast<double>(N * C);
// //         for (Size n = 0; n < N; ++n) {
// //             for (Size c = 0; c < C; ++c) {
// //                 grad[{n,c}] = static_cast<T>(inv * static_cast<double>(pred[{n,c}] - target[{n,c}]));
// //             }
// //         }
// //         return grad;
// //     }
// // };

// }