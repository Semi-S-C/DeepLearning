#pragma once

#include <string>
#include <vector>
#include <fstream> // 用于文件读取
#include <memory>    // 用于 std::unique_ptr
#include <iostream>

#include "Dataset.hpp"
#include "../Tensor/Tensor.hpp"


namespace SNN {

/* MNIST 文件格式
MNIST 官方二进制文件以大端（Big-Endian）格式存储：MNIST 最早是在 UNIX 系统上制作的，UNIX 机器通常用大端
现在大部分 PC（x86/x86_64）都是 小端架构，直接用 read() 读出来的四个字节顺序跟 CPU 期望的不一样

大端 vs 小端
大端 (Big-Endian)：高字节存在低地址，低字节存在高地址： 例如十六进制 0x00000803 在内存里按字节存：00 00 08 03
小端 (Little-Endian)：低字节存在低地址，高字节存在高地址： 同样的数在小端机器内存里会存成：03 08 00 00

比如 MNIST 图像文件的魔数是 0x00000803：，文件里的字节顺序：00 00 08 03
小端机器直接读 int32：会当作 0x03080000，整数值就错了
所以我们要手动把字节反过来组合，变成正确的整数。

标准的 MNIST 数据集全部是 单通道、28×28 的手写数字图像，像素值范围是 0–255，数据类型是 uint8
MNIST 官方数据集有 4 个二进制文件：

文件名	内容
train-images-idx3-ubyte	训练集图像
train-labels-idx1-ubyte	训练集标签
t10k-images-idx3-ubyte	测试集图像
t10k-labels-idx1-ubyte	测试集标签
图像文件（images）头部结构
偏移 (byte)	长度	类型	含义
0	4	int32 (BE)	魔数 (magic number)
4	4	int32 (BE)	图像数量
8	4	int32 (BE)	图像行数
12	4	int32 (BE)	图像列数
16	...	unsigned byte	图像像素数据，逐像素
说明：
    魔数：图像文件固定是 2051 (0x00000803)
    像素：单通道，灰度，0-255，uint8

标签文件（labels）头部结构
偏移 (byte)	长度	类型	含义
0	4	int32 (BE)	魔数 (magic number)
4	4	int32 (BE)	标签数量
8	...	unsigned byte	标签数据，0-9
说明：
    魔数：标签文件固定是 2049 (0x00000801)

*/

using namespace std;

// MNIST 数据集类: 继承自 Dataset 基类，专门负责提供 MNIST 手写数字数据集. MNIST 数据集通过分离的图像数据和对应的标签数据，存储在特定的 IDX 文件格式中
template<typename T> class DatasetMnist {
private:
    std::string imagePath_ = "";
    std::string labelPath_ = "";
    bool isFlattend = false;    //数据集是否已做了展平处理
    bool isNormalized = false;  //数据集是否已做了归一化处理
    
    std::vector<std::shared_ptr<Tensor<T>>> images_;   // 存储样本数据。每个样本是一个图像数据(存储在Tensor中)。
    std::vector<unsigned char> labels_; // 存储标签数据。每个标签是一个字节。

    // std::vector<std::unique_ptr<Tensor<T>>> trainSet_; // 训练数据集
    // std::vector<unsigned char> trainLabels_; // 训练数据集标签

    // std::vector<std::unique_ptr<Tensor<T>>> verifySet_; // 训练数据集
    // std::vector<unsigned char> verifyLabels_; // 训练数据集标签

    // std::vector<std::unique_ptr<Tensor<T>>> testSet_; // 训练数据集
    // std::vector<unsigned char> testLabels_; // 训练数据集标签
    
    // float trainRate_ = 0.8f;   // 训练集比例
    // float verifyRate_ = 0.1f;  // 验证集比例
    // float testRate_ = 0.1f;    // 测试集比例

    // // 新增：用于getItem的临时缓冲区，保证返回的DataItem指针在函数外仍然有效
    // mutable std::vector<unsigned char> tmp_item_buffer_;
public:
#pragma region 构造和析构
    // 析构函数
    ~DatasetMnist() { Dispose(); }
    // 构造函数: [imagePath: 图像文件的路径] [labelPath: 标签文件的路径]
    DatasetMnist(const std::string& imagePath, const std::string& labelPath) { imagePath_ = imagePath; labelPath_ = labelPath; }
    // 释放对象
    void Dispose() noexcept { images_.clear(); labels_.clear(); }
#pragma endregion

#pragma region 属性函数
    // 获取数据集的描述信息: [std::string 数据集的描述]
    std::string description() const { return "Mnist Dataset"; }

    // 获取数据集中的样本数量: [return 数据集中的数据项数量]
    size_t count() const { return images_.size(); }
    // 获取数据集中的样本尺寸: [return 数据集中的数据项数量]
    size_t getSampleSize() const { return 784; } // 28 * 28
    // 获取数据集中的样本形状(维度信息): [return 数据集中图像的形状{行,列}]
    Vec<Size> getSampleShape() const { return isFlattend ? Vec<Size>{1, 784} : Vec<Size>{28, 28}; }
    // 获取图像的行数（高度）: [int 图像的行数]
    int getRows() const { return isFlattend ? 1 : 28; }
    // 获取图像的列数（宽度）: [int 图像的列数。]
    int getCols() const { return isFlattend ? 784 : 28; }

    // 获取数据集中指定索引的图像: [index 数据项的索引]
    // std::unique_ptr<Tensor<T>> getItem(size_t index) const;
    // 获取数据集中指定索引的标签: [index 标签索引] [return: 标签值（0-9）] [throw: std::out_of_range 如果索引超出范围]
    // unsigned char getLabel(size_t index) const;

    // 获取批量图像数据:
    std::vector<std::shared_ptr<Tensor<T>>> getItems() const { return images_; }
    // 获取批量标签数据:
    std::vector<unsigned char> getLabels() const { return labels_; }

    // // 获取批量图像数据: [indices 图像索引列表] [return: 批量图像数据] 
    // std::vector<std::shared_ptr<Tensor<T>>>& getBatchItems(const std::vector<size_t>& indices) const; // 形状为[batch_size, 784]（展平后）
    // // 获取批量标签数据: [indices 标签索引列表] [return: 批量标签数据] 
    // std::vector<unsigned char> getBatchLabels(const std::vector<size_t>& indices) const;

    // // 获取数据集中指定索引的数据项: [index 数据项的索引] [DataItem 包含图像数据和标签的数据项] [std::out_of_range 如果索引超出范围]
    // std::pair<std::unique_ptr<Tensor<T>>, unsigned char> getItem(size_t index) const;

#pragma endregion

#pragma region 功能函数
    // 加载数据集: [return: 加载成功返回 true，否则返回 false]
    bool load(bool isFlatten = false, bool isNormalize = false) {   // override;
        this->Dispose();
        this->images_ = loadImages<T>(imagePath_, isFlatten, isNormalize);
        this->labels_ = loadLabels<unsigned char>(labelPath_);
        this->isFlattend = isFlatten;
        this->isNormalized = isNormalize;
        return (this->images_.size() > 0) && (this->labels_.size()) > 0 && (this->images_.size() == this->labels_.size());
    }    
    // 拆分数据集: [index 起始位置] [count 数量] [return 返回拆分后的数据子集] [std::out_of_range 如果索引超出范围]
    // DatasetMnist<T> split(size_t index, size_t count);

    // // 拆分数据集:[mode: 拆分模式(0=顺序拆分, 1=随机拆分)]
    // void setSplit(float trainRate = 0.8f, float verifyRate = 0.1f, float testRate = 0.1f, int mode = 0);
    // // 获取数据集
    // std::vector<std::unique_ptr<Tensor<T>>> getSplit(int type);
    // // 获取数据集标签
    // std::vector<unsigned char> getSplitLabel(int type);

#pragma endregion

#pragma region 静态函数
    // // 随机排序(打乱数据):返回打乱后的序列
    // std::vector<size_t> randomOrder(size_t size);

    // 加载 MNIST 数据集图像
    template<typename _Tp> static std::vector<std::shared_ptr<Tensor<_Tp>>> loadImages(std::string path, bool isFlatten = false, bool isNormalize = false) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Failed to open file: " + path);

        uint32_t magic, count, rows, cols;
        file.read(reinterpret_cast<char*>(&magic), 4);  // 魔数
        file.read(reinterpret_cast<char*>(&count), 4);  // 图像数量
        file.read(reinterpret_cast<char*>(&rows), 4);   // 图像行数
        file.read(reinterpret_cast<char*>(&cols), 4);   // 图像列数

        if (magic != (uint32_t)2051) { magic = swapEndian(magic); count = swapEndian(count); rows = swapEndian(rows); cols = swapEndian(cols); }
        if (magic != (uint32_t)2051) throw std::runtime_error("It's not a MNIST image file: " + path);
        
        std::vector<std::shared_ptr<Tensor<_Tp>>> images;   // 存储样本(图像)数据。每个样本是一个字节数组(存储在Tensor中)。
        Vec<Size> shape = isFlatten ? Vec<Size>{1, 784} : Vec<Size>{28, 28};
        if (isNormalize) {
            for (uint32_t i = 0; i < count; ++i) {
                // 在堆上分配内存(效率更高)，加载单张MNIST数据, 单个数据大小为 784 bytes
                unsigned char buffer[rows * cols];  
                file.read(reinterpret_cast<char*>(buffer), rows * cols);  // 读取数据
                // 创建 Tensor 存储图像数据，形状为[rows, cols]
                std::shared_ptr<Tensor<_Tp>> image = std::make_shared<Tensor<_Tp>>(shape);  // 直接调用Tensor的构造函数，避免使用 Tensor<T>(rows，cols) 方式创建临时对象
                // std::shared_ptr<Tensor<_Tp>> image = std::make_shared<Tensor<T>>(Tensor<T>(static_cast<size_t>(rows), static_cast<size_t>(cols))); // 避免使用此方式创建临时对象
                
                // // 判断是否为 float 数据类型
                // if constexpr (std::is_same<_Tp, float>::value) {
                //     std::cout << "float" << endl;
                // } else {
                //     std::cout << "not float" << endl;
                // }

                for (size_t i = 0; i < rows * cols; ++i){
                    (*image)[i] = static_cast<_Tp>(buffer[i]) / _Tp{255}; // 避免使用整除 static_cast<_Tp>(buffer[i] / 255);
                }
                images.push_back(std::move(image));
            }
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                // 在堆上分配内存(效率更高)，加载单张MNIST数据, 单个数据大小为 784 bytes
                unsigned char buffer[rows * cols];  
                file.read(reinterpret_cast<char*>(buffer), rows * cols);  // 读取数据
                // 创建 Tensor 存储图像数据，形状为[rows, cols]
                std::shared_ptr<Tensor<_Tp>> image = std::make_shared<Tensor<_Tp>>(shape);  // 直接调用Tensor的构造函数，避免使用 Tensor<T>(rows，cols) 方式创建临时对象
                // std::shared_ptr<Tensor<_Tp>> image = std::make_shared<Tensor<T>>(Tensor<T>(static_cast<size_t>(rows), static_cast<size_t>(cols))); // 避免使用此方式创建临时对象
                for (size_t i = 0; i < rows * cols; ++i){
                    (*image)[i] = static_cast<_Tp>(buffer[i]);
                }
                images.push_back(std::move(image));
            }
        }
        return images;
    }
    
    // 加载 MNIST 数据集标签
    template<typename _Tp> static std::vector<_Tp> loadLabels(std::string path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Failed to open file: " + path);

        uint32_t magic, count;
        file.read(reinterpret_cast<char*>(&magic), 4);  // 魔数
        file.read(reinterpret_cast<char*>(&count), 4);  // 标签数量

        if (magic != (uint32_t)2049) { magic = swapEndian(magic);  count = swapEndian(count); }
        if (magic != (uint32_t)2049) throw std::runtime_error("It's not a MNIST label file: " + path);

        std::vector<_Tp> labels(count);
        // 判断是否为 unsigned char 数据类型
        if constexpr (std::is_same<_Tp, unsigned char>::value) {
            file.read(reinterpret_cast<char*>(labels.data()), count);   // 一次读取整个字节序列(效率比使用for循环一次读取一个字节高得多)
        } else {
            std::vector<unsigned char> buffers(count);
            file.read(reinterpret_cast<char*>(buffers[0]), count);      // 只调用一次I/O操作加载所有字节数据(效率比每次for循环都调用I/O操作要高得多)
            for (uint32_t i = 0; i < count; ++i) {
                labels[i] = static_cast<_Tp>(buffers[i]);
            }
        }
        return labels;
    }
#pragma endregion

private:
#pragma region 内部函数
    // 字节序大小端互换：(如果是大端则转为小端，如果是小端则转为大端)
    static uint32_t swapEndian(uint32_t i) { return ((i & 0xFF) << 24) | ((i & 0xFF00) << 8) | ((i & 0xFF0000) >> 8) | ((i & 0xFF000000) >> 24); }
 
    // 判断一个数是否为2的幂[alignment: 对齐值] [return: 是否有效] [描述: 检查对齐值是否为2的幂]
    static bool isPowerOfTwo(size_t alignment) noexcept { return alignment > 0 && (alignment & (alignment - 1)) == 0; }
 
    // 分配内存：[size: 分配大小] [alignment: 对齐要求] [return: 内存指针] [描述: 分配指定大小和对齐的内存块]
    static char* allocate(size_t size, size_t alignment) {
        if (size == 0) { return nullptr; }
        if (!isPowerOfTwo(alignment)) { throw std::bad_alloc(); }
        char* ptr = nullptr;
         // 平台特定的对齐内存分配：[描述: 根据不同平台使用最优的对齐分配函数]
    #ifdef _WIN32
        // Windows平台使用_aligned_malloc
        // ptr = _aligned_malloc(size, alignment);
        ptr = reinterpret_cast<char*>(_aligned_malloc(sizeof(char) * size, alignment));
    #elif defined(__APPLE__) || defined(__linux__)
        // POSIX平台使用posix_memalign
        void* raw_ptr = nullptr;
        if (posix_memalign(&raw_ptr, alignment, sizeof(char) * size) != 0) {
            raw_ptr = nullptr;
        }
        ptr = reinterpret_cast<char*>(raw_ptr);
    #else
        // 其他平台的回退方案：使用标准malloc并检查对齐
        size_t total_bytes = sizeof(char) * size;
        if (alignment <= alignof(std::max_align_t)) {
            ptr = reinterpret_cast<char*>(std::malloc(total_bytes));
        } else {
            // 手动对齐分配：分配额外空间用于对齐调整
            size_t total_size = total_bytes + alignment - 1 + sizeof(void*);
            void* raw_ptr = std::malloc(total_size);
            if (raw_ptr) {
                // 计算对齐后的地址
                uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw_ptr) + sizeof(void*) + alignment - 1) & ~(alignment - 1);
                ptr = reinterpret_cast<char*>(aligned_addr);
                // 在对齐地址前存储原始指针，用于释放
                *(reinterpret_cast<void**>(ptr) - 1) = raw_ptr;
            }
        }
    #endif
        // 分配失败处理：[描述: 分配失败时抛出标准异常]
        if (!ptr) { throw std::bad_alloc(); }
        return ptr;
    }
#pragma endregion

public:
#pragma region 静态函数
    // 将标签转为独热编码
    template<typename _Tp> static std::vector<std::shared_ptr<Tensor<_Tp>>> toOneHot(const std::vector<unsigned char>& labels, size_t numClasses){
        std::vector<std::shared_ptr<Tensor<_Tp>>> oneHotList;
        for (size_t i = 0; i < labels.size(); i++) {
            std::shared_ptr<Tensor<_Tp>> oneHot = std::make_shared<Tensor<_Tp>>(T{0}, Vec<Size>{numClasses});    // 注意这里需要将数据初始化为-
            (*oneHot)[labels[i]] = _Tp{1};
            oneHotList.push_back(std::move(oneHot));
        }
        return oneHotList;
    }
    // 将标签转为独热编码
    template<typename _Tp> static std::shared_ptr<Tensor<_Tp>> createOneHot(const std::vector<unsigned char>& labels, size_t numClasses){
        std::shared_ptr<Tensor<_Tp>> oneHot = std::make_shared<Tensor<_Tp>>(labels.size(), numClasses);
        for (size_t i = 0; i < labels.size(); i++) {
            (*oneHot)[{i, labels[i]}] = _Tp{1};
        }
        return std::move(oneHot);
    }
#pragma endregion 

};

}

