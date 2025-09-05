#include <glog/logging.h>
#include <gtest/gtest.h>

#include <vector>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include <cmath>

#include "../../Include/Dataset/DatasetMnist.hpp"
#include "../../Include/Network/Network.hpp"
#include "../../Include/Network/NetworkSequential.hpp"
#include "../../Include/Layer/LayerLinear.hpp"
#include "../../Include/Layer/LayerReLU.hpp"
#include "../../Include/Layer/LayerSoftmax.hpp"
// #include "../../Include/Layer/LayerNormal.hpp"
// #include "../../Include/Network/Loss.hpp"

using namespace SNN;

// 测试加载训练数据集
TEST(Network, train) {
    // 加载数据集
    DatasetMnist<float> dataset("D:\\5.DataSet\\MNIST_data\\train-images.idx3-ubyte", "D:\\5.DataSet\\MNIST_data\\train-labels.idx1-ubyte");
    dataset.load(true, true);
    auto images = dataset.getItems();
    auto labels = dataset.getLabels();
    // 拆分数据集

    // 将标签转为 float 类型 的 独热编码
    auto target = DatasetMnist<float>::toOneHot<float>(labels, 10);

    // 定义最小顺序网络（将归一化作为计算图中的第一层）
    NetworkSequential<float> net;
    net.setParam("MSE", "SGD", 2, 0.01f); // 学习率稍大，便于快速下降
    // net.addLayer(std::make_unique<LayerNormal<char>>("norm01", 0.0f, 1.0f));
    auto layer1 = std::make_unique<LayerLinear<float>>("Linear 784 -> 128", 784, 128);
    layer1->load("D:/6.LibrarySpace/SimpleNetwork/SimpleNetwork/relu.csv");
    net.addLayer(std::move(layer1));
    net.addLayer(std::make_unique<LayerReLU<float>>("relu1"));
    auto layer2 = std::make_unique<LayerLinear<float>>("Linear 128 -> 10", 784, 10);
    layer2->load("D:/6.LibrarySpace/SimpleNetwork/SimpleNetwork/softmax.csv");
    net.addLayer(std::move(layer2));
    net.addLayer(std::make_unique<LayerSoftmax<float>>("softmax"));

    // net.addLayer(std::make_unique<LayerLinear<float>>("Linear 784 -> 128", 784, 128));
    // net.addLayer(std::make_unique<LayerReLU<float>>("relu1"));
    // net.addLayer(std::make_unique<LayerLinear<float>>("Linear 128 -> 10", 128, 10));
    // net.addLayer(std::make_unique<LayerSoftmax<float>>("softmax"));

    // 训练模型
    net.train(images, target);

    // EXPECT_EQ(ds.getRows(), 28);
    // EXPECT_EQ(ds.getCols(), 28);

}
