// #pragma once

// #include "../Tensor/Tensor.hpp"

// namespace SNN {

// template<typename T>
// struct LossMSE {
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

// }