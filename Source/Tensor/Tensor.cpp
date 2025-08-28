#include "../../Include/Tensor/Tensor.hpp"
#include "../../Include/Utils/Types.hpp"
#include <numeric> //std::accumulate
#include <algorithm> // std::fill_n
#include <new> // std::bad_alloc
#include <cstdlib> // std::malloc, std::free
#include <random> // std::random_device, std::mt19937
#include <type_traits>
#include <cstdint>
#include <cstddef>
#include <utility>
#include <functional>
#include <stdexcept>

#ifdef _WIN32
#include <malloc.h> // _aligned_malloc, _aligned_free
#endif
#if defined(__APPLE__) || defined(__linux__)
#include <cstdlib> // posix_memalign
#endif

// using Device = SNN::Device;

namespace SNN {


#pragma region 静态构造 
    // 初始化
    template <typename T> Tensor<T> Tensor<T>::Create(Size size, SNN::Device device, MemoryLayout layout) { return Tensor<T>(size, device, layout); }
    template <typename T> Tensor<T> Tensor<T>::Create(Size rows, Size cols, SNN::Device device, MemoryLayout layout) { return Tensor<T>(rows, cols, device, layout); }
    template <typename T> Tensor<T> Tensor<T>::Create(Size channels, Size rows, Size cols, SNN::Device device, MemoryLayout layout) { return Tensor<T>(channels, rows, cols, device, layout); }
    template <typename T> Tensor<T> Tensor<T>::Create(const Vec<Size>& shape, SNN::Device device, MemoryLayout layout) { return Tensor<T>(shape, device, layout); }
    // 初始化
    template <typename T> Tensor<T> Tensor<T>::Create(const T& value, Size size, SNN::Device device, MemoryLayout layout) { Tensor<T> t(size, device, layout);  t.initData(value); return t; }
    template <typename T> Tensor<T> Tensor<T>::Create(const T& value, Size rows, Size cols, SNN::Device device, MemoryLayout layout) { Tensor<T> t(rows, cols, device, layout); t.initData(value); return t; }
    template <typename T> Tensor<T> Tensor<T>::Create(const T& value, Size channels, Size rows, Size cols, SNN::Device device, MemoryLayout layout) { Tensor<T> t(channels, rows, cols, device, layout); t.initData(value); return t; }
    template <typename T> Tensor<T> Tensor<T>::Create(const T& value, const Vec<Size>& shape, SNN::Device device, MemoryLayout layout) { Tensor<T> t(shape, device, layout); t.initData(value); return t; }
    // 随机初始化
    template <typename T> Tensor<T> Tensor<T>::Randn(const T& min, const T& max, Size size, SNN::Device device, MemoryLayout layout) { Tensor<T> t(size, device, layout); t.initData(min, max); return t; }
    template <typename T> Tensor<T> Tensor<T>::Randn(const T& min, const T& max, Size rows, Size cols, SNN::Device device, MemoryLayout layout) { Tensor<T> t(rows, cols, device, layout); t.initData(min, max); return t; }
    template <typename T> Tensor<T> Tensor<T>::Randn(const T& min, const T& max, Size channels, Size rows, Size cols, SNN::Device device, MemoryLayout layout) { Tensor<T> t(channels, rows, cols, device, layout); t.initData(min, max); return t; }
    template <typename T> Tensor<T> Tensor<T>::Randn(const T& min, const T& max, const Vec<Size>& shape, SNN::Device device, MemoryLayout layout) { Tensor<T> t(shape, device, layout); t.initData(min, max); return t; }
    // // 将内存初始化为0
    // template <typename T> Tensor<T> Tensor<T>::Zero(T value, Size size, Device device, MemoryLayout layout) { return Tensor<T>::Create(T{0}, size, device, layout); }
    // template <typename T> Tensor<T> Tensor<T>::Zero(T value, Size rows, Size cols, Device device, MemoryLayout layout) { return Tensor<T>::Create(T{0}, rows, cols, device, layout); }
    // template <typename T> Tensor<T> Tensor<T>::Zero(T value, Size channels, Size rows, Size cols, Device device, MemoryLayout layout) { return Tensor<T>::Create(T{0}, channels, rows, cols, device, layout); }
    // // 将内存初始化为1
    // template <typename T> Tensor<T> Tensor<T>::Ones(T value, Size size, Device device, MemoryLayout layout) { return Tensor<T>::Create(T{1}, size, device, layout); }
    // template <typename T> Tensor<T> Tensor<T>::Ones(T value, Size rows, Size cols, Device device, MemoryLayout layout) { return Tensor<T>::Create(T{1}, rows, cols, device, layout); }
    // template <typename T> Tensor<T> Tensor<T>::Ones(T value, Size channels, Size rows, Size cols, Device device, MemoryLayout layout) { return Tensor<T>::Create(T{1}, channels, rows, cols, device, layout); }
#pragma endregion

#pragma region 构造和析构
    // 析构函数
    template<typename T> Tensor<T>::~Tensor(){ deallocate(this->data_); }

    // 显示构造函数: 创建向量形式的张量，如偏置项、一维卷积核等
    template<typename T> Tensor<T>::Tensor(Size size, SNN::Device device, MemoryLayout layout) : device_(device), layout_(layout) {
        this->shape_ = Vec<Size>{size};
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
        // this->Zero(data_, count); // 数据初始化
    }

    template<typename T> Tensor<T>::Tensor(Size rows, Size cols, SNN::Device device, MemoryLayout layout) : device_(device), layout_(layout) {
        if (rows == 1) { this->shape_ = Vec<Size>{cols}; } 
        else { this->shape_ = Vec<Size>{rows, cols}; }
        // data_ = arma::Cube<T>(rows, cols, 1);
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
        // this->Zero(data_, this->size()); // 数据初始化
    }

    template<typename T> Tensor<T>::Tensor(Size channels, Size rows, Size cols, SNN::Device device, MemoryLayout layout) : device_(device), layout_(layout) {
        if (channels == 1 && rows == 1) { this->shape_ = Vec<Size>{cols}; } 
        else if (channels == 1) { this->shape_ = Vec<Size>{rows, cols}; } 
        else { this->shape_ = Vec<Size>{channels, rows, cols}; } 
        // data_ = arma::Cube<T>(rows, cols, channels); //注意：armadillo的参数顺序
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
        // this->Zero(data_, this->size()); // 数据初始化
    }

    // 
    template<typename T> Tensor<T>::Tensor(const Vec<Size>& shape, SNN::Device device, MemoryLayout layout): shape_(shape), device_(device), layout_(layout) {
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
    }
    // 从形状和初始值构造 张量
    template<typename T> Tensor<T>::Tensor(const T& value, const Vec<Size>& shape, SNN::Device device, MemoryLayout layout): shape_(shape), device_(device), layout_(layout) {
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
        this->initData(value); // 数据初始化: 使用单参数版本进行全填充
    }

    // 拷贝构造和移动构造
    template<typename T> Tensor<T>::Tensor(Tensor<T>&& other) noexcept: 
        shape_(std::move(other.shape_)),
        strides_(std::move(other.strides_)),
        device_(other.device_),
        layout_(other.layout_),
        data_(other.data_) {
        // 重置源对象：[描述: 确保移动后源对象处于有效状态] 值类型不用管，引用类型需要重置
        other.data_ = nullptr;  //
        
    }
    // 拷贝赋值和移动赋值
    template<typename T> Tensor<T>& Tensor<T>::operator=(Tensor<T>&& other) noexcept {
        if (this != &other){
            // 释放当前对象的所有资源
            this->deallocate(this->data_);
            // 移动对象资源
            this->data_ = other.data_;
            this->shape_ = std::move(other.shape_);
            this->strides_ = std::move(other.strides_);
            this->device_ = other.device_;
            this->layout_ = other.layout_;
            // 重置对象资源
            other.data_ = nullptr;  //
        }
        return *this; 
        }
#pragma endregion

#pragma region 操作符重载
    // 元素访问 (单索引)
    template<typename T> T& Tensor<T>::operator[](Size index)  { return data_[index]; } // { if (index >= count_) { thsrow std::out_of_range("Index out of bounds."); } return data_[index]; }
    // 元素访问 (多维索引)
    template<typename T> T& Tensor<T>::operator[](const Vec<Size>& indices) { return data_[toIndex(indices)]; }
    // 元素访问 (单索引) const 版
    template<typename T> const T& Tensor<T>::operator[](Size index) const { return data_[index]; } // { if (index >= count_) { throw std::out_of_range("Index out of bounds."); } return data_[index]; }
    // 元素访问 (多维索引)
    template<typename T> const T& Tensor<T>::operator[](const Vec<Size>& indices) const  { return data_[toIndex(indices)]; }

    // 标量运算符 +
    template<typename T> Tensor<T> Tensor<T>::operator+(T scalar) const {
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] + scalar; }
        return result;
    }
    // 标量运算符 +
    template<typename T> Tensor<T> Tensor<T>::operator-(T scalar) const {
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] - scalar; }
        return result;
    }
    // 标量运算符 +
    template<typename T> Tensor<T> Tensor<T>::operator*(T scalar) const {
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] * scalar; }
        return result;
    }
    // 标量运算符 +
    template<typename T> Tensor<T> Tensor<T>::operator/(T scalar) const {
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] / scalar; }
        return result;
    }

    // 重载操作符 +
    template<typename T> Tensor<T> Tensor<T>::operator+(const Tensor<T>& other) const { 
        // 数据验证
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] + other.data_[i]; }
        return result;
    }
    // 重载操作符 -
    template<typename T> Tensor<T> Tensor<T>::operator-(const Tensor<T>& other) const { 
        // 数据验证
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] - other.data_[i]; }
        return result;
    }
    // 重载操作符 *
    template<typename T> Tensor<T> Tensor<T>::operator*(const Tensor<T>& other) const { 
        // 数据验证
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] * other.data_[i]; }
        return result;
    }
    // 重载操作符 /
    template<typename T> Tensor<T> Tensor<T>::operator/(const Tensor<T>& other) const { 
        // 数据验证
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<T> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] / other.data_[i]; }
        return result;
    }

    // 重载操作符 ==
    template<typename T> Tensor<bool> Tensor<T>::operator==(const Tensor<T>& other) const { 
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<bool> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] == other.data_[i]; }
        return result;
    }
    // 重载操作符 !=
    template<typename T> Tensor<bool> Tensor<T>::operator!=(const Tensor<T>& other) const { 
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<bool> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] != other.data_[i]; }
        return result;
    }
    // 重载操作符 >
    template<typename T> Tensor<bool> Tensor<T>::operator>(const Tensor<T>& other) const { 
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<bool> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] > other.data_[i]; }
        return result;
    }
    // 重载操作符 >=
    template<typename T> Tensor<bool> Tensor<T>::operator>=(const Tensor<T>& other) const { 
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<bool> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] >= other.data_[i]; }
        return result;
    }
    // 重载操作符 <
    template<typename T> Tensor<bool> Tensor<T>::operator<(const Tensor<T>& other) const { 
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<bool> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] < other.data_[i]; }
        return result;
    }
    // 重载操作符 <=
    template<typename T> Tensor<bool> Tensor<T>::operator<=(const Tensor<T>& other) const { 
        if (this->shape_ != other.shape_) { throw std::runtime_error("Tensor shapes must match for element-wise addition."); }
        Tensor<bool> result(shape_);
        for (Size i = 0; i < count_; ++i) { result[i] = this->data_[i] <= other.data_[i]; }
        return result;
    }
#pragma endregion

#pragma region 初始化函数
    // 将内存初始化为指定值
    template<typename T> void Tensor<T>::initData(const T& value) {  
        if (data_ != nullptr) 
        { std::fill_n(data_, size(), value); } }
    
    // 随机初始化: 生成指定范围的随机值（通用版本，非bool）
    template<typename T> void Tensor<T>::initData(const T& min, const T& max) {
        if (data_ != nullptr && min < max) {
            std::random_device rd;
            std::mt19937 gen(rd());
            
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                std::uniform_int_distribution<T> dis(min, max);
                for (size_t i = 0; i < size(); ++i) {
                    data_[i] = dis(gen);
                }
            } else if constexpr (std::is_floating_point_v<T>) {
                std::uniform_real_distribution<T> dis(min, max);
                for (size_t i = 0; i < size(); ++i) {
                    data_[i] = dis(gen);
                }
            } else {
                // 其他类型：回退为填充最小值
                std::fill_n(data_, size(), min);
            }
        }
    }

    // 针对bool类型的特化：min和max若相等则统一填充，否则按0.5概率生成真假
    template<> inline void Tensor<bool>::initData(const bool& min, const bool& max) {
        if (data_ == nullptr) return;
        if (min == max) { std::fill_n(data_, size(), min); return; }
        std::random_device rd;
        std::mt19937 gen(rd());
        std::bernoulli_distribution dis(0.5);  // 生成伯努利分布（Bernoulli distribution）的随机数
        for (size_t i = 0; i < size(); ++i) {
            bool isTrueOrFalse = dis(gen);
            data_[i] = isTrueOrFalse;
            // data_[i] = dis(gen);
      }
    }

    // // 针对bool类型的特化：min和max若相等则统一填充，否则生成0/1随机值（显式以字节写入，保证可视化为0x00/0x01）
    // template<> inline void Tensor<bool>::initData(const bool& min, const bool& max) {
    //     if (data_ == nullptr) return;
    //     const uint8_t lo = static_cast<uint8_t>(min ? 1 : 0);
    //     const uint8_t hi = static_cast<uint8_t>(max ? 1 : 0);
    //     if (lo == hi) {
    //         std::fill_n(data_, size(), static_cast<bool>(lo));
    //         return;
    //     }
    //     std::random_device rd;
    //     std::mt19937 gen(rd());
    //     std::uniform_int_distribution<int> dis(static_cast<int>(lo), static_cast<int>(hi));
    //     uint8_t* bytes = reinterpret_cast<uint8_t*>(data_);
    //     for (size_t i = 0; i < size(); ++i) {
    //         bytes[i] = static_cast<uint8_t>(dis(gen)); // 显式按字节写入，确保为0x00或0x01
    //     }
    // }
#pragma endregion

#pragma region 属性
    // 检查张量数据是否为空
    template<typename T> bool Tensor<T>::empty() const { return count_ == 0; }
    // 获取张量中元素的总数: 用途：内存分配和管理; 循环遍历所有元素; 计算存储空间大小; 验证数据完整性
    template<typename T> Size Tensor<T>::size() const { return count_; }
    // 获取张量的行数(高度维度): 在深度学习中的含义：对于图像数据：表示图像的高度(像素数); 对于权重矩阵：表示输入特征的维度; 对于特征图：表示特征图的高度
    template<typename T> Size Tensor<T>::rows() const {
        const size_t dims = shape_.size();
        if (dims == 0) { return 0; }
        if (dims == 3) { return shape_[1]; }
        if (dims == 2) { return shape_[0]; }
        // dims == 1
        return 1;
    }
    // 获取张量的列数(宽度维度): 在深度学习中的含义：对于图像数据：表示图像的宽度(像素数); 对于权重矩阵：表示输出特征的维度; 对于特征图：表示特征图的宽度
    template<typename T> Size Tensor<T>::cols() const {
        const size_t dims = shape_.size();
        if (dims == 0) { return 0; }
        if (dims == 3) { return shape_[2]; }
        if (dims == 2) { return shape_[1]; }
        // dims == 1
        return shape_[0];
    }
    // 获取张量的通道数(深度维度): 在深度学习中的含义：对于RGB图像：通常为3(红、绿、蓝通道); 对于灰度图像：通常为1; 对于特征图：表示特征的数量或滤波器的数量; 对于卷积核：表示输入通道数或输出通道数
    template<typename T> Size Tensor<T>::channels() const {
        const size_t dims = shape_.size();
        if (dims == 0) { return 0; }
        if (dims == 3) { return shape_[0]; }
        // dims == 2 or 1
        return 1;
    }

    // 获取张量的 形状 信息
    template<typename T> Vec<Size> Tensor<T>::Shape() const { return shape_; }
    // 获取张量的 Device 信息
    template<typename T> Device Tensor<T>::Device() const { return device_; }
    // 获取张量的 MemoryLayout 信息
    template<typename T> MemoryLayout Tensor<T>::Layout() const { return layout_; }
    // 获取张量的拷贝:[isCopyData: 是否复制张量数据]
    template<typename T> Tensor<T> Tensor<T>::Clone(bool isCopyData) const {
        Tensor<T> t = Tensor<T>::Create(this->Shape(), this->Device(), this->Layout());
        if (isCopyData) for (size_t i = 0; i < count_; i++) { t[i] = this->data_[i]; }
        return t;
    }
#pragma endregion

#pragma region 迭代器
    // // 返回一个位于 begin 位置的迭代器，迭代器本质是一个类对象，内部保存一个范围状态，创建一个TensorIterator<T>并初始化，就可以得到一个初始位置的迭代器对象
    // template<typename T>
    // TensorIterator<T> Tensor<T>::begin() { return TensorIterator<T>(storage_.data(), shape_, strides_); }
    // // 常量版本的迭代器 begin 函数:返回只读迭代器，const 限定的是成员函数begin()本身，表示该函数不会修改调用它的Tensor<T>对象的状态‌ const T限定的是T本身，表示不能修改T对象的状态
    // template<typename T>
    // TensorIterator<const T> Tensor<T>::begin() const { return TensorIterator<const T>(storage_.data(), shape_, strides_); }

    // // 非常量版本的迭代器 end 函数:返回指向"末尾之后"位置的可修改迭代器 [1.返回类型：可修改元素的迭代器 2.调用条件：只能在 非常量对象 上调用]
    // template<typename T>
    // TensorIterator<T> Tensor<T>::end(){
    //     Indices end_indices(shape_.size(), 0);
    //     if (!shape_.empty()) { end_indices[0] = shape_[0]; }
    //     return TensorIterator<T>(storage_.data(), shape_, strides_, end_indices);
    // }
    // // 非常量版本的迭代器 end 函数:返回指向"末尾之后"位置的可修改迭代器 [1.返回类型：可修改元素的迭代器 2.调用条件：只能在 非常量对象 上调用]
    // template<typename T>
    // TensorIterator<const T> Tensor<T>::end() const {
    //     Indices end_indices(shape_.size(), 0);
    //     if (!shape_.empty()) { end_indices[0] = shape_[0]; }
    //     return TensorIterator<const T>(storage_.data(), shape_, strides_, end_indices);
    // }
#pragma endregion

#pragma region 数据访问
    // // 获取数据指针
    // template<typename T> T* Tensor<T>::data() { return storage_.data(); }
    
    // template<typename T> const T* Tensor<T>::data() const { return storage_.data(); }

    // // 获取总元素数
    // template<typename T> size_t Tensor<T>::getTotalElements() const { return std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>()); }
#pragma endregion

    
#pragma region 辅助函数
    // // 分配存储
    // template<typename T>
    // void Tensor<T>::allocateStorage(){
    //     if (!shape_.empty()) {
    //         size_t total_size = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
    //         auto& config = TensorConfig::getInstance();
    //         storage_ = TensorStorage<T>(total_size, device_, config.getCurrentConfig().memory_alignment);
    //     }
    // }
    // // 填充值
    // template<typename T>
    // void Tensor<T>::fill(const T& value){ std::fill(begin(), end(), value); }
#pragma endregion

#pragma region 功能函数
    // 获取张量数据的最大、最小值
    template<typename T> std::pair<T, T> Tensor<T>::minMax() const {
        if (empty()) throw std::runtime_error("Tensor is empty, cannot compute min and max.");
        T minVal = data_[0]; T maxVal = data_[0];
        for (size_t i = 0; i < count_; i++)
        {
            if (data_[i] < minVal) minVal = data_[i];
            if (data_[i] > maxVal) maxVal = data_[i];
        }
        return std::pair<T, T>(minVal, maxVal);
    }
    // 获取张量数据的最大、最小值的索引位置
    // template<typename T> std::pair<T, T> Tensor<T>::minMaxLoc() const { }
#pragma endregion

#pragma region 辅助函数
    // 分配内存：[size: 分配大小] [alignment: 对齐要求] [return: 内存指针] [描述: 分配指定大小和对齐的内存块]
    template<typename T> T* Tensor<T>::allocate(size_t size, size_t alignment) {
        if (size == 0) { return nullptr; }
        if (!isPowerOfTwo(alignment)) { throw std::bad_alloc(); }
        T* ptr = nullptr;
         // 平台特定的对齐内存分配：[描述: 根据不同平台使用最优的对齐分配函数]
    #ifdef _WIN32
        // Windows平台使用_aligned_malloc
        // ptr = _aligned_malloc(size, alignment);
        ptr = reinterpret_cast<T*>(_aligned_malloc(sizeof(T) * size, alignment));
    #elif defined(__APPLE__) || defined(__linux__)
        // POSIX平台使用posix_memalign
        void* raw_ptr = nullptr;
        if (posix_memalign(&raw_ptr, alignment, sizeof(T) * size) != 0) {
            raw_ptr = nullptr;
        }
        ptr = reinterpret_cast<T*>(raw_ptr);
    #else
        // 其他平台的回退方案：使用标准malloc并检查对齐
        size_t total_bytes = sizeof(T) * size;
        if (alignment <= alignof(std::max_align_t)) {
            ptr = reinterpret_cast<T*>(std::malloc(total_bytes));
        } else {
            // 手动对齐分配：分配额外空间用于对齐调整
            size_t total_size = total_bytes + alignment - 1 + sizeof(void*);
            void* raw_ptr = std::malloc(total_size);
            if (raw_ptr) {
                // 计算对齐后的地址
                uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(raw_ptr) + sizeof(void*) + alignment - 1) & ~(alignment - 1);
                ptr = reinterpret_cast<T*>(aligned_addr);
                // 在对齐地址前存储原始指针，用于释放
                *(reinterpret_cast<void**>(ptr) - 1) = raw_ptr;
            }
        }
    #endif
        // 分配失败处理：[描述: 分配失败时抛出标准异常]
        if (!ptr) { throw std::bad_alloc(); }
        return ptr;
    }

    // 释放内存：[ptr: 内存指针] [描述: 释放之前分配的内存块]
    template<typename T> void Tensor<T>::deallocate(T* ptr) noexcept {
        if (!ptr) { return ; } 
        // 平台特定的内存释放：[描述: 根据分配时使用的函数选择对应的释放函数]
    #ifdef _WIN32
        // Windows平台使用_aligned_free
        _aligned_free(ptr);
    #elif defined(__APPLE__) || defined(__linux__)
        // POSIX平台使用标准free
        std::free(ptr);
    #else
        // 其他平台的回退方案：检查是否为手动对齐分配
        if (reinterpret_cast<uintptr_t>(ptr) % alignof(std::max_align_t) == 0) {
            std::free(ptr); // 标准对齐，直接释放
        } else {
            void* raw_ptr = *(reinterpret_cast<void**>(ptr) - 1); // 手动对齐分配，需要获取原始指针
            std::free(raw_ptr);
        }
    #endif
    }
 
    // 将内存初始化为0
    template<typename T> void Tensor<T>::Zero(T* ptr, std::size_t count){ if (ptr && count > 0) std::fill_n(ptr, count, T{0}); }
    // 将内存初始化为1
    template<typename T> void Tensor<T>::Ones(T* ptr, std::size_t count){ if (ptr && count > 0) std::fill_n(ptr, count, T{1}); }
    // 判断一个数是否为2的幂[alignment: 对齐值] [return: 是否有效] [描述: 检查对齐值是否为2的幂]
    template<typename T> bool Tensor<T>::isPowerOfTwo(size_t alignment) noexcept { return alignment > 0 && (alignment & (alignment - 1)) == 0; }
#pragma endregion


#pragma region 静态函数
    // 静态函数：根据形状和布局计算步长
    template<typename T>
    Vec<Stride> Tensor<T>::calcStrides(const Vec<Size>& shape, MemoryLayout layout){
        if (shape.empty()) { return {}; }

        Vec<Stride> strides(shape.size());

        if (layout == MemoryLayout::RowMajor) {
            // 行主序：最后一个维度步长为1，从末尾向前递增
            strides.back() = 1;
            for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        }
        else if (layout == MemoryLayout::ColumnMajor) {
            // 列主序：第一个维度步长为1，从开头向后递增
            strides[0] = 1;
            for (size_t i = 1; i < shape.size(); ++i) {
                strides[i] = strides[i - 1] * shape[i - 1];
            }
        }
        else {
            // 自定义布局，默认使用行主序
            strides.back() = 1;
            for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        }

        return strides;
    }
#pragma endregion

#pragma region  
    // 计算多维索引对应的线性索引
    template <typename T> Size Tensor<T>::toIndex(const Vec<Size>& indices) const {
        if (indices.size() != shape_.size()) { throw std::out_of_range("Number of indices must match tensor dimensions."); }
        Size linear_index = 0;
        for (Size i = 0; i < indices.size(); ++i) {
            if (indices[i] >= shape_[i]) { throw std::out_of_range("Index out of bounds for dimension " + std::to_string(i)); }
            linear_index += indices[i] * strides_[i];
        }
        return linear_index;
    }
#pragma endregion

#pragma region 显示实例化模板对象
    // 显式实例化常用类型
    template class Tensor<bool>;        // Armadillo不支持bool类型
    template class Tensor<float>;
    template class Tensor<double>;
    template class Tensor<int32_t>;
    template class Tensor<int64_t>;
    template class Tensor<int16_t>;
    template class Tensor<int8_t>;      // Armadillo不支持int8_t类型
    template class Tensor<uint32_t>;
    template class Tensor<uint64_t>;
    template class Tensor<uint16_t>;
    template class Tensor<uint8_t>;
#pragma endregion

}
