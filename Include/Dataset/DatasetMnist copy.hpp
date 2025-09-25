// #pragma once

// #include <string>
// #include <vector>
// #include <fstream> // 用于文件读取
// #include "Dataset.hpp"
// #include "../Tensor/Tensor.hpp"


// namespace SNN {

// // MNIST 数据集类: 继承自 Dataset 基类，专门负责提供 MNIST 手写数字数据集. MNIST 数据集通过分离的图像数据和对应的标签数据，存储在特定的 IDX 文件格式中
// template<typename T> class MnistDataset : public Dataset {
// private:
//     std::string image_file_path_;
//     std::string label_file_path_;

//     // 存储图像数据。每个图像是一个字节数组。
//     std::unique_ptr<Tensor<T>> images_;  // 形状: [num_samples, 28, 28]
//     // 存储标签数据。每个标签是一个字节。
//     std::vector<unsigned char> labels_;

//     int num_items_;
//     int num_rows_;
//     int num_cols_;
//     // 新增：用于getItem的临时缓冲区，保证返回的DataItem指针在函数外仍然有效
//     mutable std::vector<unsigned char> tmp_item_buffer_;
// public:
// #pragma region 构造和析构
//     // 析构函数
//     ~MnistDataset() override;
//     // 构造函数: [image_path MNIST 图像文件的路径 (例如 "train-images.idx3-ubyte")] [label_path MNIST 标签文件的路径 (例如 "train-labels.idx1-ubyte")]
//     MnistDataset(const std::string& image_path, const std::string& label_path);
// #pragma endregion

// #pragma region 属性函数
//     // 获取数据集的大小（数据项数量）: [size_t 数据集中的数据项数量]
//     size_t size() const override;
//     // 获取图像的行数（高度）: [int 图像的行数]
//     int getRows() const;
//     // 获取图像的列数（宽度）: [int 图像的列数。]
//     int getCols() const;
//     // 获取数据集中指定索引的数据项: [index 数据项的索引] [DataItem 包含图像数据和标签的数据项] [std::out_of_range 如果索引超出范围]
//     DataItem getItem(size_t index) const override;
//     // 获取数据集的描述信息: [std::string 数据集的描述]
//     std::string description() const override;
//     // 从 IDX 文件中读取魔数和维度信息，这个函数专门用于解析 IDX 文件头部: [ifs 输入文件流] [expected_magic_data_type 期望的数据类型魔数 (例如 0x08 for ubyte)] [expected_magic_dims 期望的维度数量魔数 (例如 0x03 for 3D images, 0x01 for 1D labels)] [dimensions 输出参数，存储读取到的维度大小] [bool 如果头部信息符合预期返回 true，否则返回 false]
//     bool readIdxHeader(std::ifstream& ifs, unsigned char expected_magic_data_type, unsigned char expected_magic_dims, std::vector<int>& dimensions);
//     // 将大端序4字节整数转换为小端序: [bytes 指向包含4字节大端序字节数组的指针] [int 转换后的整数]
//     int readIntBigEndian(const char* bytes) const;
// #pragma endregion

// #pragma region 功能函数
//     // 加载 MNIST 数据集: [return: 加载成功返回 true，否则返回 false]
//     bool load() override;
//     // 获取指定索引的标签: [index 标签索引] [return: int 标签值（0-9）] [throw: std::out_of_range 如果索引超出范围]
//     int getLabel(size_t index) const;
//     // 获取批量图像数据: [indices 图像索引列表] [return: Tensor<T> 批量图像数据，形状为[batch_size, 784]（展平后）]
//     Tensor<T> getBatchImages(const std::vector<size_t>& indices) const;
//     // 获取批量标签数据: [indices 标签索引列表] [return: std::vector<int> 批量标签数据] 
//     std::vector<int> getBatchLabels(const std::vector<size_t>& indices) const;
// #pragma endregion


// };

// }

