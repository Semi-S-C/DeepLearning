// #pragma once

// #include <vector>
// #include <string>
// #include <stdexcept> // 用于 std::runtime_error

// #include "../Tensor/Tensor.hpp"


// namespace SNN {
   
// // 数据项结构体，用于封装单个数据样本及其标签
// struct DataItem {
//     void* data = nullptr;         // 指向实际数据的指针，具体类型由子类决定
//     void* label= nullptr;        // 指向实际标签的指针，具体类型由子类决定
//     size_t data_size = 0;   // 数据的大小（例如，字节数或元素个数）
//     size_t label_size = 0;  // 标签的大小
// };

// // template<typename T1, typename T2> struct DataItem {
// //     T2 label_;
// //     std::unique_ptr<Tensor<T1>> data_;
// //     void* data = nullptr;         // 指向实际数据的指针，具体类型由子类决定
// //     void* label= nullptr;        // 指向实际标签的指针，具体类型由子类决定
// //     size_t data_size = 0;   // 数据的大小（例如，字节数或元素个数）
// //     size_t label_size = 0;  // 标签的大小
// // };

  
// // 数据集抽象基类。定义了所有数据集类型都应遵循的通用接口。子类需要实现加载数据、获取数据项和数据集大小等纯虚函数。
// template<typename T> class Dataset {
// private:
//     std::string dataPath_ = "";
//     std::string labelPath_ = "";
//     // std::vector<std::shared_ptr<Tensor<T>>> samples_;   // 存储样本(图像)数据。每个样本是一个字节数组(存储在Tensor中)。
//     // std::vector<unsigned char> labels_; // 存储标签数据。每个标签是一个字节。

// public:
// #pragma region 构造与析构
//     // 虚析构函数，确保子类对象能被正确销毁。
//     virtual ~Dataset() = default;
// #pragma endregion

// #pragma region 属性函数
//     // 获取数据集的大小（样本数量）: [size_t 数据集中的样本数量] [备注: 子类需要实现具体的获取逻辑。]
//     virtual size_t size() const = 0;
//     // 获取数据集的描述信息: [std::string 数据集的描述]
//     virtual std::string description() const { return "Generic Dataset"; }
// #pragma endregion

// #pragma region 功能函数
//     // 加载数据集:bool 如果加载成功返回 true，否则返回 false。子类需要实现具体的加载逻辑。
//     virtual bool load() = 0;
//     // 保存数据集:bool 如果加载成功返回 true，否则返回 false。子类需要实现具体的加载逻辑。
//     virtual bool save() = 0;
//     // 获取数据集中指定索引的数据项: [index: 数据项的索引] [DataItem 返回包含数据和标签的数据项] [std::out_of_range 如果索引超出范围] [备注: 子类需要实现具体的获取逻辑]
//     virtual DataItem getItem(size_t index) const = 0;
//     // 未来可以添加数据预处理相关的接口，例如：
//     // virtual void setTransform(std::function<DataItem(DataItem)> transform_fn) = 0;
//     // virtual void clearTransform() = 0;
// #pragma endregion

// #pragma region 扩展功能
// // // 下载原始文件
// // void download();
// // // 哈希校验（md5/sha256）
// // void verifyIntegrity();
// #pragma endregion

// };

// }

