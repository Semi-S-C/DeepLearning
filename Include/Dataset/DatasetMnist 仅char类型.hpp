// #pragma once

// #include <string>
// #include <vector>
// #include <fstream> // 用于文件读取
// #include <memory>    // 用于 std::unique_ptr
// #include "Dataset.hpp"
// #include "../Tensor/Tensor.hpp"


// namespace SNN {

// /* MNIST 文件格式
// MNIST 官方二进制文件以大端（Big-Endian）格式存储：MNIST 最早是在 UNIX 系统上制作的，UNIX 机器通常用大端
// 现在大部分 PC（x86/x86_64）都是 小端架构，直接用 read() 读出来的四个字节顺序跟 CPU 期望的不一样

// 大端 vs 小端
// 大端 (Big-Endian)：高字节存在低地址，低字节存在高地址： 例如十六进制 0x00000803 在内存里按字节存：00 00 08 03
// 小端 (Little-Endian)：低字节存在低地址，高字节存在高地址： 同样的数在小端机器内存里会存成：03 08 00 00

// 比如 MNIST 图像文件的魔数是 0x00000803：，文件里的字节顺序：00 00 08 03
// 小端机器直接读 int32：会当作 0x03080000，整数值就错了
// 所以我们要手动把字节反过来组合，变成正确的整数。

// 标准的 MNIST 数据集全部是 单通道、28×28 的手写数字图像，像素值范围是 0–255，数据类型是 uint8
// MNIST 官方数据集有 4 个二进制文件：

// 文件名	内容
// train-images-idx3-ubyte	训练集图像
// train-labels-idx1-ubyte	训练集标签
// t10k-images-idx3-ubyte	测试集图像
// t10k-labels-idx1-ubyte	测试集标签
// 图像文件（images）头部结构
// 偏移 (byte)	长度	类型	含义
// 0	4	int32 (BE)	魔数 (magic number)
// 4	4	int32 (BE)	图像数量
// 8	4	int32 (BE)	图像行数
// 12	4	int32 (BE)	图像列数
// 16	...	unsigned byte	图像像素数据，逐像素
// 说明：
//     魔数：图像文件固定是 2051 (0x00000803)
//     像素：单通道，灰度，0-255，uint8

// 标签文件（labels）头部结构
// 偏移 (byte)	长度	类型	含义
// 0	4	int32 (BE)	魔数 (magic number)
// 4	4	int32 (BE)	标签数量
// 8	...	unsigned byte	标签数据，0-9
// 说明：
//     魔数：标签文件固定是 2049 (0x00000801)

// */

// using namespace std;

// // MNIST 数据集类: 继承自 Dataset 基类，专门负责提供 MNIST 手写数字数据集. MNIST 数据集通过分离的图像数据和对应的标签数据，存储在特定的 IDX 文件格式中
// template<typename T = float> class DatasetMnist {
// private:
//     // std::string dataPath_ = "";
//     // std::string labelPath_ = "";
    
//     // std::vector<std::unique_ptr<Tensor<T>>> samples_;   // 存储样本(图像)数据。每个样本是一个字节数组(存储在Tensor中)。
//     // std::vector<unsigned char> labels_; // 存储标签数据。每个标签是一个字节。

//     // std::vector<std::unique_ptr<Tensor<T>>> trainSet_; // 训练数据集
//     // std::vector<unsigned char> trainLabels_; // 训练数据集标签

//     // std::vector<std::unique_ptr<Tensor<T>>> verifySet_; // 训练数据集
//     // std::vector<unsigned char> verifyLabels_; // 训练数据集标签

//     // std::vector<std::unique_ptr<Tensor<T>>> testSet_; // 训练数据集
//     // std::vector<unsigned char> testLabels_; // 训练数据集标签

//     // int itemSize_ = 0;      // 存储标签数据。每个标签是一个字节。
//     // int itemRows_ = 0;      // 存储标签数据。每个标签是一个字节。
//     // int itemCols_ = 0;      // 存储标签数据。每个标签是一个字节。

    
//     // float trainRate_ = 0.8f;   // 训练集比例
//     // float verifyRate_ = 0.1f;  // 验证集比例
//     // float testRate_ = 0.1f;    // 测试集比例

//     // // 新增：用于getItem的临时缓冲区，保证返回的DataItem指针在函数外仍然有效
//     // mutable std::vector<unsigned char> tmp_item_buffer_;
// public:
// #pragma region 构造和析构
//     // 析构函数
//     ~DatasetMnist();
//     // 构造函数: [samplePath: MNIST 图像文件的路径 (例如 "train-images.idx3-ubyte")] [labelPath: MNIST 标签文件的路径 (例如 "train-labels.idx1-ubyte")]
//     // DatasetMnist(const std::string& samplePath, const std::string& labelPath);
// #pragma endregion

// #pragma region 属性函数
//     // // 获取数据集的大小（数据项数量）: [size_t 数据集中的数据项数量]
//     // size_t size() const { return itemSize_; }
//     // // 获取图像的行数（高度）: [int 图像的行数]
//     // int getRows() const { return itemRows_; }
//     // // 获取图像的列数（宽度）: [int 图像的列数。]
//     // int getCols() const { return itemCols_; }

//     // // 获取数据集的描述信息: [std::string 数据集的描述]
//     // std::string description() const;
//     // // 获取数据集中指定索引的数据项: [index 数据项的索引] [DataItem 包含图像数据和标签的数据项] [std::out_of_range 如果索引超出范围]
//     // DataItem getItem(size_t index) const;
//     // // 获取指定索引的标签: [index 标签索引] [return: int 标签值（0-9）] [throw: std::out_of_range 如果索引超出范围]
//     // int getLabel(size_t index) const;
//     // // 获取批量图像数据: [indices 图像索引列表] [return: Tensor<T> 批量图像数据，形状为[batch_size, 784]（展平后）]
//     // Tensor<T> getBatchImages(const std::vector<size_t>& indices) const;
//     // // 获取批量标签数据: [indices 标签索引列表] [return: std::vector<int> 批量标签数据] 
//     // std::vector<int> getBatchLabels(const std::vector<size_t>& indices) const;
//     // // 从 IDX 文件中读取魔数和维度信息，这个函数专门用于解析 IDX 文件头部: [ifs 输入文件流] [expected_magic_data_type 期望的数据类型魔数 (例如 0x08 for ubyte)] [expected_magic_dims 期望的维度数量魔数 (例如 0x03 for 3D images, 0x01 for 1D labels)] [dimensions 输出参数，存储读取到的维度大小] [bool 如果头部信息符合预期返回 true，否则返回 false]
//     // bool readIdxHeader(std::ifstream& ifs, unsigned char expected_magic_data_type, unsigned char expected_magic_dims, std::vector<int>& dimensions);
//     // // 将大端序4字节整数转换为小端序: [bytes 指向包含4字节大端序字节数组的指针] [int 转换后的整数]
//     // int readIntBigEndian(const char* bytes) const;
// #pragma endregion

// #pragma region 功能函数
//     // // 加载数据集: [return: 加载成功返回 true，否则返回 false]
//     // bool load();    // override;
//     // // 拆分数据集:[mode: 拆分模式(0=顺序拆分, 1=随机拆分)]
//     // void setSplit(float trainRate = 0.8f, float verifyRate = 0.1f, float testRate = 0.1f, int mode = 0);
//     // // 获取数据集
//     // std::vector<std::unique_ptr<Tensor<T>>> getSplit(int type);
//     // // 获取数据集标签
//     // std::vector<unsigned char> getSplitLabel(int type);
//     // // 随机排序(打乱数据):返回打乱后的序列
//     // std::vector<size_t> randomOrder(size_t size);
// #pragma endregion

// #pragma region 静态函数
//     // 加载 MNIST 数据集图像
//     static std::vector<std::unique_ptr<Tensor<char>>> loadImages(std::string path) {
//         std::ifstream file(path, std::ios::binary);
//         if (!file) throw std::runtime_error("Failed to open file: " + path);

//         uint32_t magic, count, rows, cols;
//         file.read(reinterpret_cast<char*>(&magic), 4);
//         file.read(reinterpret_cast<char*>(&count), 4);
//         file.read(reinterpret_cast<char*>(&rows), 4);
//         file.read(reinterpret_cast<char*>(&cols), 4);

//         if (magic != (uint32_t)2051) {
//             magic = toBigEndian(magic); 
//             count = toBigEndian(count);
//             rows = toBigEndian(rows);
//             cols = toBigEndian(cols);
//         }
//         if (magic != (uint32_t)2051) throw std::runtime_error("Is not a MNIST file: " + path);

//         std::vector<std::unique_ptr<Tensor<char>>> images;   // 存储样本(图像)数据。每个样本是一个字节数组(存储在Tensor中)。
//         for (uint32_t i = 0; i < count; ++i) {
//             // 创建 Tensor 存储图像数据，形状为[num_items, num_rows, num_cols]
//             char* data = allocate(rows * cols, MEMORY_ALIGNMENT);   // 分配内存
//             file.read(reinterpret_cast<char*>(data), rows * cols);  // 读取数据
//             Vec<Size> size = Vec<Size>(static_cast<size_t>(rows), static_cast<size_t>(cols));
//             std::unique_ptr<Tensor<char>> image = std::make_unique<Tensor<char>>(Tensor<char>(data, Vec<Size>{static_cast<size_t>(rows), static_cast<size_t>(cols)}));
//             images.push_back(std::move(image));
//         }
//         return images;
//     }
//     // 加载 MNIST 数据集标签
//     static std::vector<unsigned char> loadLabels(std::string path) {
//         std::ifstream file(path, std::ios::binary);
//         if (!file) throw std::runtime_error("Failed to open file: " + path);

//         uint32_t magic, count;
//         file.read(reinterpret_cast<char*>(&magic), 4);
//         file.read(reinterpret_cast<char*>(&count), 4);
//         magic = toBigEndian(magic);
//         count = toBigEndian(count);

//         std::vector<unsigned char> labels(count);
//         for (uint32_t i = 0; i < count; ++i) {
//             file.read(reinterpret_cast<char*>(&labels[i]), 1);
//             // unsigned char label = 0;
//             // file.read(reinterpret_cast<char*>(&label), 1);
//             // labels[i] = label;// static_cast<int>(label);
//         }
//         return labels;
//     }
// #pragma endregion

// private:
// #pragma region 内部函数
//     static uint32_t toBigEndian(uint32_t i) {
//         unsigned char c1 = i & 255;
//         unsigned char c2 = (i >> 8) & 255;
//         unsigned char c3 = (i >> 16) & 255;
//         unsigned char c4 = (i >> 24) & 255;
//         return (static_cast<uint32_t>(c1) << 24) |
//             (static_cast<uint32_t>(c2) << 16) |
//             (static_cast<uint32_t>(c3) << 8) | c4;
//     }

//     uint32_t toBigEndian(const char* bytes) {
//         // MNIST 文件使用大端字节序存储整数
//         return static_cast<unsigned char>(
//             (static_cast<unsigned char>(bytes[0]) << 24) |
//             (static_cast<unsigned char>(bytes[1]) << 16) |
//             (static_cast<unsigned char>(bytes[2]) << 8) |
//             (static_cast<unsigned char>(bytes[3]))
//             );
//     }

//     // // 将大端序4字节整数转换为小端序
//     // int readIntBigEndian(const char* bytes) const {
//     //     // MNIST 文件使用大端字节序存储整数
//     //     return static_cast<int>(
//     //         (static_cast<unsigned char>(bytes[0]) << 24) |
//     //         (static_cast<unsigned char>(bytes[1]) << 16) |
//     //         (static_cast<unsigned char>(bytes[2]) << 8) |
//     //         (static_cast<unsigned char>(bytes[3]))
//     //         );
//     // }

//     // // 从 IDX 文件中读取魔数和维度信息
//     // bool readIdxHeader(std::ifstream& ifs, unsigned char expected_magic_data_type, unsigned char expected_magic_dims, std::vector<int>& dimensions) {
//     //     char magic_number_buffer[4];
//     //     ifs.read(magic_number_buffer, 4);
//     //     if (ifs.gcount() != 4) {
//     //         // 读取魔数失败
//     //         std::cerr << "Error: Failed to read magic number." << std::endl;
//     //         return false;
//     //     }

//     //     // 检查魔数前两个字节是否为0
//     //     if (magic_number_buffer[0] != 0 || magic_number_buffer[1] != 0) {
//     //         std::cerr << "Error: Invalid magic number (first two bytes not zero)." << std::endl;
//     //         return false;
//     //     }

//     //     // 检查数据类型 (第三个字节)
//     //     if (static_cast<unsigned char>(magic_number_buffer[2]) != expected_magic_data_type) {
//     //         std::cerr << "Error: Magic number indicates unexpected data type. Expected: "
//     //             << static_cast<int>(expected_magic_data_type)
//     //             << ", Got: " << static_cast<int>(magic_number_buffer[2]) << std::endl;
//     //         return false;
//     //     }

//     //     // 检查维度数量 (第四个字节)
//     //     unsigned char num_dimensions = static_cast<unsigned char>(magic_number_buffer[3]);
//     //     if (num_dimensions != expected_magic_dims) {
//     //         std::cerr << "Error: Magic number indicates unexpected number of dimensions. Expected: "
//     //             << static_cast<int>(expected_magic_dims)
//     //             << ", Got: " << static_cast<int>(num_dimensions) << std::endl;
//     //         return false;
//     //     }

//     //     dimensions.resize(num_dimensions);
//     //     char dim_buffer[4];
//     //     for (unsigned char i = 0; i < num_dimensions; ++i) {
//     //         ifs.read(dim_buffer, 4);
//     //         if (ifs.gcount() != 4) {
//     //             std::cerr << "Error: Failed to read dimension size " << static_cast<int>(i) << std::endl;
//     //             return false;
//     //         }
//     //         dimensions[i] = readIntBigEndian(dim_buffer);
//     //     }
//     //     return true;
//     // }
 
//     // 判断一个数是否为2的幂[alignment: 对齐值] [return: 是否有效] [描述: 检查对齐值是否为2的幂]
//     static bool isPowerOfTwo(size_t alignment) noexcept { return alignment > 0 && (alignment & (alignment - 1)) == 0; }
 
//     // 分配内存：[size: 分配大小] [alignment: 对齐要求] [return: 内存指针] [描述: 分配指定大小和对齐的内存块]
//     static char* allocate(size_t size, size_t alignment) {
//         if (size == 0) { return nullptr; }
//         if (!isPowerOfTwo(alignment)) { throw std::bad_alloc(); }
//         char* ptr = nullptr;
//          // 平台特定的对齐内存分配：[描述: 根据不同平台使用最优的对齐分配函数]
//     #ifdef _WIN32
//         // Windows平台使用_aligned_malloc
//         // ptr = _aligned_malloc(size, alignment);
//         ptr = reinterpret_cast<char*>(_aligned_malloc(sizeof(char) * size, alignment));
//     #elif defined(__APPLE__) || defined(__linux__)
//         // POSIX平台使用posix_memalign
//         void* raw_ptr = nullptr;
//         if (posix_memalign(&raw_ptr, alignment, sizeof(char) * size) != 0) {
//             raw_ptr = nullptr;
//         }
//         ptr = reinterpret_cast<char*>(raw_ptr);
//     #else
//         // 其他平台的回退方案：使用标准malloc并检查对齐
//         size_t total_bytes = sizeof(char) * size;
//         if (alignment <= alignof(std::max_align_t)) {
//             ptr = reinterpret_cast<char*>(std::malloc(total_bytes));
//         } else {
//             // 手动对齐分配：分配额外空间用于对齐调整
//             size_t total_size = total_bytes + alignment - 1 + sizeof(void*);
//             void* raw_ptr = std::malloc(total_size);
//             if (raw_ptr) {
//                 // 计算对齐后的地址
//                 uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw_ptr) + sizeof(void*) + alignment - 1) & ~(alignment - 1);
//                 ptr = reinterpret_cast<char*>(aligned_addr);
//                 // 在对齐地址前存储原始指针，用于释放
//                 *(reinterpret_cast<void**>(ptr) - 1) = raw_ptr;
//             }
//         }
//     #endif
//         // 分配失败处理：[描述: 分配失败时抛出标准异常]
//         if (!ptr) { throw std::bad_alloc(); }
//         return ptr;
//     }
// #pragma endregion


// };

// }

