// #include <glog/logging.h>
// #include <gtest/gtest.h>

// #include <vector>
// #include <numeric>
// #include <algorithm>
// #include <stdexcept>
// #include <memory>
// #include <cmath>

// #include "../../Include/Dataset/DatasetMnist.hpp"
// // #include "../../Include/Network/NetworkSequential.hpp"
// // #include "../../Include/Layer/LayerLinear.hpp"
// // #include "../../Include/Layer/LayerReLU.hpp"
// // #include "../../Include/Layer/LayerSoftmax.hpp"
// // #include "../../Include/Layer/LayerNormal.hpp"
// // #include "../../Include/Network/Loss.hpp"

// using namespace SNN;

// // // 基础加载测试：确认能成功读取本地MNIST文件，并校验尺寸
// // TEST(DatasetMnist, ConstructAndSize) {
// //     std::string train_images_path = "D:\\5.DataSet\\MNIST_data\\train-images.idx3-ubyte";
// //     std::string train_labels_path = "D:\\5.DataSet\\MNIST_data\\train-labels.idx1-ubyte";
// //     // 从数据集读取出来的数据是原始数据(char类型)，通过数据集的预处理，将其转为可供神经网络直接处理的数据(FP32.FP16,BF16,INT8，FP8等)
// //     auto images = DatasetMnist<float>::loadImages<float>(train_images_path);
// //     auto labels = DatasetMnist<float>::loadLabels<unsigned char>(train_labels_path);

// //     // auto& image = images[100];  // unique_ptr 不能复制, 因此这里使用 auto& 不转移所有权，只引用
// //     auto image = images[100];   // shared_ptr 可复制, 因此这里使用 auto
// //     EXPECT_EQ(image->size(), 784);

// //     // MnistDataset<float> ds(train_images_path, train_labels_path);
// //     // ASSERT_TRUE(ds.load()) << "无法加载MNIST, 请检查路径是否正确: " << train_images_path;
// //     EXPECT_EQ(images.size(), 60000);
// //     EXPECT_EQ(labels.size(), 60000);
// //     // EXPECT_EQ(ds.getRows(), 28);
// //     // EXPECT_EQ(ds.getCols(), 28);

// //     // // 取一个小批次，检查展平后形状
// //     // Tensor<float> X, Y;
// //     // build_batch_from_dataset(ds, 0, 8, X, Y);
// //     // EXPECT_EQ(X.rows(), 8);
// //     // EXPECT_EQ(X.cols(), 784);
// //     // EXPECT_EQ(Y.rows(), 8);
// //     // EXPECT_EQ(Y.cols(), 10);
// // }

// // 基础加载测试：确认能成功读取本地MNIST文件，并校验尺寸
// TEST(DatasetMnist, Load) {
//     std::string train_images_path = "D:\\5.DataSet\\MNIST_data\\train-images.idx3-ubyte";
//     std::string train_labels_path = "D:\\5.DataSet\\MNIST_data\\train-labels.idx1-ubyte";
//     // 从数据集读取出来的数据是原始数据(char类型)，通过数据集的预处理，将其转为可供神经网络直接处理的数据(FP32.FP16,BF16,INT8，FP8等)
//     DatasetMnist<float> dataset(train_images_path, train_labels_path);
//     dataset.load(false, false);
//     auto images1 = dataset.getItems();
//     auto labels1 = dataset.getLabels();

//     // 将标签转为 float 类型 的 独热编码
//     auto target = DatasetMnist<float>::createOneHot<float>(labels1, 10);
//     // target->summary();   //打印数据信息


//     auto image1 = images1[100];   // shared_ptr 可复制, 因此这里使用 auto
//     // auto& image = images[100];  // unique_ptr 不能复制, 因此这里使用 auto& 不转移所有权，只引用
//     EXPECT_EQ(images1.size(), 60000);
//     EXPECT_EQ(labels1.size(), 60000);
//     EXPECT_EQ(image1->size(), 784);
//     EXPECT_EQ(image1->rows(), 28);
//     EXPECT_EQ(image1->cols(), 28);
//     image1->summary();   //打印数据信息
//     image1->summary(16);   //打印数据信息

//     // 测试加载的同时进行展平和归一化
//     dataset.load(false, true);   //重新加载数据集
//     auto images2 = dataset.getItems();
//     auto labels2 = dataset.getLabels();
//     auto image2 = images2[100];   // shared_ptr 可复制, 因此这里使用 auto
//     // auto& image2 = images2[100];  // unique_ptr 不能复制, 因此这里使用 auto& 不转移所有权，只引用
//     EXPECT_EQ(image2->size(), 28);
//     EXPECT_EQ(image2->rows(), 28);
//     EXPECT_EQ(image2->cols(), 784);
//     image2->summary();   //打印数据信息
//     // tempImage->summary(16, 3);   //打印数据信息

//     // 测试加载的同时进行展平和归一化
//     dataset.load(true, true);   //重新加载数据集
//     auto images3 = dataset.getItems();
//     auto labels3 = dataset.getLabels();
//     auto image3 = images3[100];   // shared_ptr 可复制, 因此这里使用 auto
//     // auto& image2 = images2[100];  // unique_ptr 不能复制, 因此这里使用 auto& 不转移所有权，只引用
//     EXPECT_EQ(image3->size(), 784);
//     EXPECT_EQ(image3->rows(), 1);
//     EXPECT_EQ(image3->cols(), 784);
//     image3->summary();   //打印数据信息
//     // tempImage->summary(16, 3);   //打印数据信息

// }

// // // 从数据集构建一个批次：X:[B,784]，Y:[B,10] one-hot
// // static void build_batch_from_dataset(MnistDataset<float>& ds, size_t begin, size_t batch_size,
// //                         Tensor<float>& X, Tensor<float>& Y) {
// //     const size_t end = std::min(begin + batch_size, ds.size());
// //     const size_t B = end - begin;
// //     std::vector<size_t> indices;
// //     indices.reserve(B);
// //     for (size_t i = 0; i < B; ++i) indices.push_back(begin + i);

// //     X = ds.getBatchImages(indices); // [B, 784]
// //     Y = Tensor<float>::Create(0.0f, static_cast<Size>(B), 10);
// //     auto labels = ds.getBatchLabels(indices);
// //     for (size_t n = 0; n < B; ++n) {
// //         const int label = labels[n];
// //         Y[{static_cast<Size>(n), static_cast<Size>(label)}] = 1.0f;
// //     }
// // }

// // // 基础加载测试：确认能成功读取本地MNIST文件，并校验尺寸
// // TEST(Dataset, ConstructAndSize) {
// //     std::string train_images_path = "D:\\5.DataSet\\MNIST_data\\train-images.idx3-ubyte";
// //     std::string train_labels_path = "D:\\5.DataSet\\MNIST_data\\train-labels.idx1-ubyte";

// //     MnistDataset<float> ds(train_images_path, train_labels_path);
// //     ASSERT_TRUE(ds.load()) << "无法加载MNIST, 请检查路径是否正确: " << train_images_path;
// //     EXPECT_GT(ds.size(), 0u);
// //     EXPECT_EQ(ds.getRows(), 28);
// //     EXPECT_EQ(ds.getCols(), 28);

// //     // 取一个小批次，检查展平后形状
// //     Tensor<float> X, Y;
// //     build_batch_from_dataset(ds, 0, 8, X, Y);
// //     EXPECT_EQ(X.rows(), 8);
// //     EXPECT_EQ(X.cols(), 784);
// //     EXPECT_EQ(Y.rows(), 8);
// //     EXPECT_EQ(Y.cols(), 10);
// // }

// // // 最小前馈网络训练：Normal(0,1)->784->32->10(ReLU+Softmax)，MSE 作为演示用损失，验证loss下降
// // TEST(Dataset, Mnist_MinFNN_Train_DecreasesLoss) {
// //     std::string train_images_path = "D:\\5.DataSet\\MNIST_data\\train-images.idx3-ubyte";
// //     std::string train_labels_path = "D:\\5.DataSet\\MNIST_data\\train-labels.idx1-ubyte";

// //     MnistDataset<float> ds(train_images_path, train_labels_path);
// //     ASSERT_TRUE(ds.load()) << "无法加载MNIST，请检查路径是否正确: " << train_images_path;

// //     // 构建一个小批次用于快速训练
// //     const size_t batch_size = 64; // 小批量，保证测试速度
// //     Tensor<float> X, Y;
// //     build_batch_from_dataset(ds, 0, batch_size, X, Y);

// //     // 定义最小顺序网络（将归一化也作为计算图中的第一层）
// //     NetworkSequential<float> net("mnist_fnn");
// //     net.setParam("MSE", "SGD", 0.1f); // 学习率稍大，便于快速下降
// //     net.addLayer(std::make_unique<LayerNormal<float>>("norm01", 0.0f, 1.0f));
// //     net.addLayer(std::make_unique<LayerLinear<float>>("fc1", 784, 32));
// //     net.addLayer(std::make_unique<LayerReLU<float>>("relu1"));
// //     net.addLayer(std::make_unique<LayerLinear<float>>("fc2", 32, 10));
// //     net.addLayer(std::make_unique<LayerSoftmax<float>>("softmax"));

// //     // 初始loss
// //     Tensor<float> pred0 = net.forward(X);
// //     float loss0 = LossMSE<float>::compute(pred0, Y);

// //     // 进行若干次迭代训练
// //     const int iters = 60; // 迭代次数适中，兼顾速度与效果
// //     float last_loss = loss0;
// //     for (int i = 0; i < iters; ++i) {
// //         auto res = net.train(X, Y);
// //         last_loss = res.first;
// //         if (i % 20 == 0) {
// //             LOG(INFO) << "iter=" << i << ", loss=" << last_loss;
// //         }
// //     }

// //     // 训练后loss
// //     Tensor<float> pred1 = net.forward(X);
// //     float loss1 = LossMSE<float>::compute(pred1, Y);

// //     // 验证损失下降（允许轻微波动，但总体应下降）
// //     EXPECT_LT(loss1, loss0) << "训练后损失未下降，loss0=" << loss0 << ", loss1=" << loss1;
// // }
