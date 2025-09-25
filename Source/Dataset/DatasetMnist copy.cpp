// #include <stdexcept> // 包含 std::runtime_error, std::out_of_range
// #include <iostream>  // 用于调试输出，生产环境可移除
// #include <memory>    // 用于 std::unique_ptr
// #include "../../Include/Dataset/DatasetMnist.hpp"

// namespace SNN {

// #pragma region 构造和析构
//     // 构造函数
//     template<typename T>
//     MnistDataset<T>::MnistDataset(const std::string& image_path, const std::string& label_path) :
//         image_file_path_(image_path), label_file_path_(label_path),
//         num_items_(0), num_rows_(0), num_cols_(0) {
//     }

//     // 析构函数
//     template<typename T>
//     MnistDataset<T>::~MnistDataset() {
//         // images_ 和 labels_ 是 std::vector，它们会在对象销毁时自动释放内存。
//         // 如果未来使用智能指针或其他数据，可能需要在此处手动释放。
//     }
// #pragma endregion

//     // 将大端序4字节整数转换为小端序
//     template<typename T>
//     int MnistDataset<T>::readIntBigEndian(const char* bytes) const {
//         // MNIST 文件使用大端字节序存储整数
//         return static_cast<int>(
//             (static_cast<unsigned char>(bytes[0]) << 24) |
//             (static_cast<unsigned char>(bytes[1]) << 16) |
//             (static_cast<unsigned char>(bytes[2]) << 8) |
//             (static_cast<unsigned char>(bytes[3]))
//             );
//     }

//     // 从 IDX 文件中读取魔数和维度信息
//     template<typename T>
//     bool MnistDataset<T>::readIdxHeader(std::ifstream& ifs, unsigned char expected_magic_data_type, unsigned char expected_magic_dims, std::vector<int>& dimensions) {
//         char magic_number_buffer[4];
//         ifs.read(magic_number_buffer, 4);
//         if (ifs.gcount() != 4) {
//             // 读取魔数失败
//             std::cerr << "Error: Failed to read magic number." << std::endl;
//             return false;
//         }

//         // 检查魔数前两个字节是否为0
//         if (magic_number_buffer[0] != 0 || magic_number_buffer[1] != 0) {
//             std::cerr << "Error: Invalid magic number (first two bytes not zero)." << std::endl;
//             return false;
//         }

//         // 检查数据类型 (第三个字节)
//         if (static_cast<unsigned char>(magic_number_buffer[2]) != expected_magic_data_type) {
//             std::cerr << "Error: Magic number indicates unexpected data type. Expected: "
//                 << static_cast<int>(expected_magic_data_type)
//                 << ", Got: " << static_cast<int>(magic_number_buffer[2]) << std::endl;
//             return false;
//         }

//         // 检查维度数量 (第四个字节)
//         unsigned char num_dimensions = static_cast<unsigned char>(magic_number_buffer[3]);
//         if (num_dimensions != expected_magic_dims) {
//             std::cerr << "Error: Magic number indicates unexpected number of dimensions. Expected: "
//                 << static_cast<int>(expected_magic_dims)
//                 << ", Got: " << static_cast<int>(num_dimensions) << std::endl;
//             return false;
//         }

//         dimensions.resize(num_dimensions);
//         char dim_buffer[4];
//         for (unsigned char i = 0; i < num_dimensions; ++i) {
//             ifs.read(dim_buffer, 4);
//             if (ifs.gcount() != 4) {
//                 std::cerr << "Error: Failed to read dimension size " << static_cast<int>(i) << std::endl;
//                 return false;
//             }
//             dimensions[i] = readIntBigEndian(dim_buffer);
//         }
//         return true;
//     }

//     // 加载 MNIST 数据集
//     template<typename T> bool MnistDataset<T>::load() {
//         // 清空旧数据，以防重复加载
//         images_.reset();
//         labels_.clear();
//         num_items_ = 0;
//         num_rows_ = 0;
//         num_cols_ = 0;

//         // --- 加载图像数据 ---
//         std::ifstream image_file(image_file_path_, std::ios::binary);
//         if (!image_file.is_open()) {
//             std::cerr << "Error: Cannot open image file: " << image_file_path_ << std::endl;
//             return false;
//         }

//         std::vector<int> image_dims;
//         // MNIST 图像: magic number 数据类型参数为 0x08 (unsigned byte), 维度数量为 3 (num_images, rows, cols)
//         if (!readIdxHeader(image_file, 0x08, 3, image_dims)) {
//             std::cerr << "Error: Failed to read or validate image file header." << std::endl;
//             image_file.close();
//             return false;
//         }

//         num_items_ = image_dims[0];
//         num_rows_ = image_dims[1];
//         num_cols_ = image_dims[2];
//         size_t image_size = static_cast<size_t>(num_rows_) * static_cast<size_t>(num_cols_);

//         // 创建Tensor存储所有图像数据，形状为[num_items, num_rows, num_cols]
//         images_ = std::make_unique<Tensor<T>>(Tensor<T>::Create({
//             static_cast<size_t>(num_items_),
//             static_cast<size_t>(num_rows_),
//             static_cast<size_t>(num_cols_)
//         }));
        
//         // 读取所有图像数据到临时缓冲区，然后转换到Tensor
//         std::vector<unsigned char> temp_buffer(image_size);
//         for (int i = 0; i < num_items_; ++i) {
//             image_file.read(reinterpret_cast<char*>(temp_buffer.data()), image_size);
//             if (image_file.gcount() != static_cast<std::streamsize>(image_size)) {
//                 std::cerr << "Error: Failed to read image data for item " << i << ". Expected " << image_size << " bytes, got " << image_file.gcount() << std::endl;
//                 image_file.close();
//                 return false;
//             }
//             // 将unsigned char数据转换为T类型并存储到Tensor中
//             for (int j = 0; j < static_cast<int>(image_size); ++j) {
//                 int row = j / num_cols_;
//                 int col = j % num_cols_;
//                 (*images_)[{static_cast<size_t>(i), static_cast<size_t>(row), static_cast<size_t>(col)}] = static_cast<T>(temp_buffer[j]);
//             }
//         }
//         image_file.close();

//         // --- 加载标签数据 ---
//         std::ifstream label_file(label_file_path_, std::ios::binary);
//         if (!label_file.is_open()) {
//             std::cerr << "Error: Cannot open label file: " << label_file_path_ << std::endl;
//             return false;
//         }

//         std::vector<int> label_dims;
//         // MNIST 标签: magic number 数据类型参数为 0x08 (unsigned byte), 维度数量为 1 (num_labels)
//         if (!readIdxHeader(label_file, 0x08, 1, label_dims)) {
//             std::cerr << "Error: Failed to read or validate label file header." << std::endl;
//             label_file.close();
//             return false;
//         }

//         if (label_dims[0] != num_items_) {
//             std::cerr << "Error: Number of labels (" << label_dims[0]
//                 << ") does not match number of images (" << num_items_ << ")." << std::endl;
//             label_file.close();
//             return false;
//         }

//         labels_.resize(num_items_);
//         label_file.read(reinterpret_cast<char*>(labels_.data()), num_items_);
//         if (label_file.gcount() != num_items_) {
//             std::cerr << "Error: Failed to read label data. Expected " << num_items_ << " bytes, got " << label_file.gcount() << std::endl;
//             label_file.close();
//             return false;
//         }
//         label_file.close();

//         std::cout << "MNIST dataset loaded successfully." << std::endl;
//         std::cout << "Number of items: " << num_items_ << std::endl;
//         std::cout << "Image dimensions: " << num_rows_ << "x" << num_cols_ << std::endl;

//         return true;
//     }

//     // 获取数据集中指定索引的数据项
//     template<typename T>
//     DataItem MnistDataset<T>::getItem(size_t index) const {
//         if (index >= num_items_) {
//             throw std::out_of_range("Index out of range in MnistDataset::getItem");
//         }
        
//         // 将指定索引的图像数据复制到临时缓冲区
//         size_t image_size = static_cast<size_t>(num_rows_) * static_cast<size_t>(num_cols_);
//         this->tmp_item_buffer_.resize(image_size);
        
//         for (int i = 0; i < num_rows_; ++i) {
//             for (int j = 0; j < num_cols_; ++j) {
//                 int flat_index = i * num_cols_ + j;
//                 this->tmp_item_buffer_[flat_index] = static_cast<unsigned char>((*images_)[{static_cast<size_t>(index), static_cast<size_t>(i), static_cast<size_t>(j)}]);
//             }
//         }
        
//         DataItem item;
//         item.data = const_cast<unsigned char*>(this->tmp_item_buffer_.data());
//         item.data_size = image_size;
//         item.label = const_cast<unsigned char*>(&this->labels_[index]); // 获取单个标签的地址
//         item.label_size = 1; // MNIST 标签是单个字节
//         return item;
//     }

//     // 获取数据集的大小（数据项数量）
//     template<typename T>
//     size_t MnistDataset<T>::size() const {
//         return num_items_;
//     }

//     // 获取数据集的描述信息
//     template<typename T>
//     std::string MnistDataset<T>::description() const {
//         return "MNIST Handwritten Digit Dataset. Images: " + std::to_string(num_items_) +
//             ", Labels: " + std::to_string(num_items_) +
//             ", Dimensions: " + std::to_string(num_rows_) + "x" + std::to_string(num_cols_);
//     }

//     // 获取图像的行数（高度）
//     template<typename T>
//     int MnistDataset<T>::getRows() const {
//         return num_rows_;
//     }

//     // 获取图像的列数（宽度）
//     template<typename T>
//     int MnistDataset<T>::getCols() const {
//         return num_cols_;
//     }

// #pragma region 功能函数
//     // 获取指定索引的标签
//     template<typename T>
//     int MnistDataset<T>::getLabel(size_t index) const {
//         if (index >= static_cast<size_t>(num_items_)) {
//             throw std::out_of_range("Index out of range in MnistDataset::getLabel");
//         }
//         return labels_[index];
//     }

//     // 获取批量图像数据
//     template<typename T>
//     Tensor<T> MnistDataset<T>::getBatchImages(const std::vector<size_t>& indices) const {
//         if (!images_) {
//             throw std::runtime_error("Dataset not loaded. Call load() first.");
//         }

//         size_t batch_size = indices.size();
//         size_t flattened_size = static_cast<size_t>(num_rows_) * static_cast<size_t>(num_cols_);

//         // 创建批量图像Tensor，形状为[batch_size, 784]（展平后）
//         Tensor<T> batch_tensor = Tensor<T>::Create({static_cast<size_t>(batch_size), static_cast<size_t>(flattened_size)});

//         for (size_t i = 0; i < batch_size; ++i) {
//             size_t img_index = indices[i];
//             if (img_index >= static_cast<size_t>(num_items_)) {
//                 throw std::out_of_range("Index out of range in MnistDataset::getBatchImages");
//             }

//             // 展平图像并复制到批量Tensor中
//             for (int row = 0; row < num_rows_; ++row) {
//                 for (int col = 0; col < num_cols_; ++col) {
//                     int flat_index = row * num_cols_ + col;
//                     batch_tensor[{static_cast<size_t>(i), static_cast<size_t>(flat_index)}] =
//                         (*images_)[{static_cast<size_t>(img_index), static_cast<size_t>(row), static_cast<size_t>(col)}];
//                 }
//             }
//         }

//         return batch_tensor;
//     }

//     // 获取批量标签数据
//     template<typename T>
//     std::vector<int> MnistDataset<T>::getBatchLabels(const std::vector<size_t>& indices) const {
//         std::vector<int> batch_labels;
//         batch_labels.reserve(indices.size());

//         for (size_t index : indices) {
//             if (index >= static_cast<size_t>(num_items_)) {
//                 throw std::out_of_range("Index out of range in MnistDataset::getBatchLabels");
//             }
//             batch_labels.push_back(labels_[index]);
//         }

//         return batch_labels;
//     }

// #pragma endregion

// #pragma region 实例化模板
//     // 显式实例化常用的模板类型
//     template class MnistDataset<float>;
//     template class MnistDataset<double>;
//     template class MnistDataset<int>;
//     template class MnistDataset<bool>;
// #pragma endregion

// }