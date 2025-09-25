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
#include <iostream>
#include <sstream>
#include <cmath>
#include <iomanip>  // for std::setw, std::setprecision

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

    // 对 Tensor 进行广播, 返回一个二维矩阵
    template <typename T> Tensor<T> Tensor<T>::Broadcast(const Tensor<T>& input, Size size, SNN::Device device, MemoryLayout layout) { // { Tensor<T> t(input, size, device, layout); return t; }
        Tensor<T> t(size, input.size(), device, layout); 
        T* src = input.data(); T* dst = t.data();
        size_t count = input.size();
        for (size_t i = 0; i < size; i++) { ::memcpy(dst + i * count, src, count * sizeof(T)); }
        return t;
    }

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
        this->shape_ = Vec<Size>{1, size};
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
    }

    template<typename T> Tensor<T>::Tensor(Size rows, Size cols, SNN::Device device, MemoryLayout layout) : device_(device), layout_(layout) {
        if (rows == 1) { this->shape_ = Vec<Size>{1, cols}; } 
        else { this->shape_ = Vec<Size>{rows, cols}; }
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
    }

    template<typename T> Tensor<T>::Tensor(Size channels, Size rows, Size cols, SNN::Device device, MemoryLayout layout) : device_(device), layout_(layout) {
        if (channels == 1 && rows == 1) { this->shape_ = Vec<Size>{1, cols}; } 
        else if (channels == 1) { this->shape_ = Vec<Size>{rows, cols}; } 
        else { this->shape_ = Vec<Size>{channels, rows, cols}; } 
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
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

    // 从形状和初始值构造 张量
    template<typename T> Tensor<T>::Tensor(T* value, const Vec<Size>& shape, SNN::Device device, MemoryLayout layout): shape_(shape), device_(device), layout_(layout) {
        this->count_ = std::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
        this->data_ = (value); // 数据初始化: 使用单参数版本进行全填充
    }
    // 对 Tensor 进行广播
    template <typename T> Tensor<T>::Tensor(const Tensor<T>& input, Size size, SNN::Device device, MemoryLayout layout): device_(device), layout_(layout) {
        this->shape_ = Vec<Size>{size, input.Shape().size()};
        this->shape_.push_back(size);        // 在最前面加一个维度
        this->shape_.insert(this->shape_.end(), input.Shape().begin(), input.Shape().end());
        this->count_ = size * input.size();//::accumulate(shape_.begin(), shape_.end(), size_t(1), std::multiplies<size_t>());
        this->data_ = this->allocate(count_, MEMORY_ALIGNMENT); // 分配存储
        this->strides_ = calcStrides(shape_, layout_); // 计算步长
        // 初始化数据
        for (size_t i = 0; i < size; i++) { ::memcpy(this->data_ + i * input.size(), input.data(), input.size()); }
    }

    // 拷贝构造和移动构造
    template<typename T> Tensor<T>::Tensor(Tensor<T>&& other) noexcept: 
        shape_(std::move(other.shape_)),
        strides_(std::move(other.strides_)),
        device_(other.device_),
        layout_(other.layout_),
        count_(other.count_),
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
            this->count_ = other.count_;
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
    // 获取数据指针
    template<typename T> T* Tensor<T>::data() { return data_; }
    // 获取数据指针
    template<typename T> T* Tensor<T>::data() const { return data_; }
    // 检查张量数据是否为空
    template<typename T> bool Tensor<T>::empty() const { return count_ == 0; }
    // 获取张量中元素的总数: 用途：内存分配和管理; 循环遍历所有元素; 计算存储空间大小; 验证数据完整性
    template<typename T> Size Tensor<T>::size() const { return count_; }
    // 获取张量的行数(高度维度): 在深度学习中的含义：对于图像数据：表示图像的高度(像素数); 对于权重矩阵：表示输入特征的维度; 对于特征图：表示特征图的高度
    template<typename T> Size Tensor<T>::rows() const {
        // return (shape_.size() == 0) ? 0 : (shape_.size() == 1 ? 1 : shape_[0]);
        size_t row = (shape_.size() == 0) ? 0 : (shape_.size() == 1 ? 1 : shape_[0]);
        return row;
        // const size_t dims = shape_.size();
        // if (dims == 0) { return 0; }
        // if (dims == 3) { return shape_[1]; }
        // if (dims == 2) { return shape_[0]; }
        // return 1;
    }
    // 获取张量的列数(宽度维度): 在深度学习中的含义：对于图像数据：表示图像的宽度(像素数); 对于权重矩阵：表示输出特征的维度; 对于特征图：表示特征图的宽度
    template<typename T> Size Tensor<T>::cols() const {
        if (shape_.size() == 0) return 0;
        if (shape_.size() == 1) return shape_[0];
        size_t columns = shape_[1];
        for (size_t i = 2; i < shape_.size(); i++) columns *= shape_[i];
        return columns;
     
        
        // const size_t dims = shape_.size();
        // if (dims == 0) { return 0; }
        // if (dims == 3) { return shape_[2]; }
        // if (dims == 2) { return shape_[1]; }
        // return shape_[0];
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

    // template<typename T> void Tensor<T>::summary(uint16_t base, uint16_t alignSize, size_t max_elements) const {
    //     size_t total_size = 1;
    //     for (auto s : shape_) total_size *= s;

    //     std::cout << "Tensor summary: ";
    //     std::cout << "Shape: [";
    //     for (size_t i = 0; i < shape_.size(); ++i) {
    //         std::cout << std::dec << shape_[i];
    //         if (i < shape_.size() - 1) std::cout << ", ";
    //     }
    //     // 设置打印进制
    //     std::cout << "], " << "Data: [" ;
    //          if (base == 10) std::cout << "base: Dec" << std::dec;
    //     else if (base == 16) std::cout << "base: Hex" << std::hex;
    //     else if (base == 8)  std::cout << "base: Hex" << std::oct;
    //     else std::cout << "default base: Hex";

    //     std::cout << ", alignSize: " << alignSize << "], " << " {" << std::endl;

    //     // size_t display_count = (max_elements > 0) ? std::min(total_size, max_elements) : total_size;
        
    //     // 在 C++ 里可以通过 <iomanip> 提供的格式控制：
    //     // std::hex：切换到十六进制输出
    //     // std::showbase：显示 0x 前缀
    //     // std::uppercase：字母用大写 A-F
    //     // std::setw(n)：固定宽度，保证对齐,需要注意的是 它只影响下一个输出项的宽度, 对于 浮点类型（float / double），std::hex 被忽略，输出流会使用默认浮点格式（通常是十进制科学计数法） setw 会对整个浮点数填充，不再单独对每个数字按位对齐

    //     // 设置打印进制

    //     if (shape_.size() == 0) {
    //     } else if (shape_.size() == 1) {
    //         for (size_t i = 0; i < count_; ++i) { std::cout << data_[i] << " "; }
    //     } else if (shape_.size() == 2) {
    //         for (size_t row = 0; row < shape_[0]; ++row) {
    //             std::cout << "  ";
    //             for (size_t col = 0; col < shape_[1]; ++col) {
    //                     std::cout << std::setw(alignSize) << static_cast<T>(data_[row * shape_[1] + col]); //  data_[row * shape_[1] + col] << " "; 
    //                 }
    //             std::cout << "," << std::endl;
    //         }
    //     }
    //     std::cout << std::dec; // 切换回10进制

    //     std::cout << "}" << std::endl;

        
    //     // for (size_t i = 0; i < display_count; ++i) {
    //     //     std::cout << std::setprecision(4) << data_[i] << " ";
    //     // }
    //     // if (display_count < total_size) {
    //     //     std::cout << "... (" << total_size - display_count << " more)";
    //     // }
    //     // std::cout << std::endl;
    // }


    // template<typename T> void Tensor<T>::summary(uint16_t base, uint16_t alignSize, size_t /*max_elements*/) const {
    //     using std::size_t;
    //     // 打印头信息
    //     std::cout << "Tensor summary: ";
    //     std::cout << "Shape: [";
    //     for (size_t i = 0; i < shape_.size(); ++i) {
    //         std::cout << std::dec << shape_[i];
    //         if (i < shape_.size() - 1) std::cout << ", ";
    //     }
    //     std::cout << "], Dims:[" << shape_.size() << "], ";

    //     // 设置 base 标签（仅用于头信息提示）
    //     std::cout << "[base: ";
    //     if (base == 10) std::cout << "Dec";
    //     else if (base == 16) std::cout << "Hex";
    //     else if (base == 8)  std::cout << "Oct";
    //     else                 std::cout << "Dec";
    //     std::cout << ", alignSize: " << alignSize << "],  Data:{" << std::endl;

    //     // 空张量处理
    //     if (shape_.empty() || count_ == 0) {
    //         std::cout << "}" << std::endl;
    //         return;
    //     }

    //     // 将单个元素转成字符串（用于计算最大宽度与输出）
    //     auto format_value = [&](const T& v) -> std::string {
    //         // 布尔
    //         if constexpr (std::is_same_v<T, bool>) {
    //             return v ? "1" : "0";
    //         }
    //         // 浮点：固定小数位，避免对齐错乱
    //         else if constexpr (std::is_floating_point_v<T>) {
    //             std::ostringstream os;
    //             os.setf(std::ios::fixed);
    //             os << std::setprecision(6) << static_cast<double>(v);
    //             return os.str();
    //         }
    //         // 其他整型（包括 char/uint8_t 等），统一按整数打印
    //         else if constexpr (std::is_integral_v<T>) {
    //             // 对于 char/unsigned char，避免输出为字符，强制转更宽类型
    //             using WiderSigned   = long long;
    //             using WiderUnsigned = unsigned long long;
    //             std::ostringstream os;
    //             if (base == 16)      os << std::uppercase << std::hex;
    //             else if (base == 8)  os << std::oct;
    //             else                 os << std::dec;
    //             if constexpr (std::is_signed_v<T>) os << static_cast<WiderSigned>(v);
    //             else                                os << static_cast<WiderUnsigned>(v);
    //             return os.str();
    //         }
    //         // 其他类型（不期望出现），fallback 到默认流输出
    //         else {
    //             std::ostringstream os;
    //             os << v;
    //             return os.str();
    //         }
    //     };

    //     // 计算本次打印的最大列宽（确保对齐）
    //     size_t maxWidth = 0;
    //     for (size_t i = 0; i < count_; ++i) {
    //         const std::string s = format_value(data_[i]);
    //         if (s.size() > maxWidth) maxWidth = s.size();
    //     }
    //     const size_t fieldWidth = std::max<size_t>(alignSize, maxWidth);

    //     // 递归打印：通用 N 维结构
    //     // indices 表示当前坐标，逐层深入；最后一维打印一行 [ ... ]
    //     auto print_recursive = [&](auto&& self, size_t dim, std::vector<Size>& indices, size_t indent) -> void {
    //         const size_t dims = shape_.size();
    //         auto print_indent = [&](size_t n) {
    //             for (size_t i = 0; i < n; ++i) std::cout << ' ';
    //         };

    //         if (dim == dims - 1) {
    //             // 最后一维：打印一行
    //             print_indent(indent);
    //             std::cout << "[ ";
    //             for (size_t i = 0; i < shape_[dim]; ++i) {
    //                 indices[dim] = static_cast<Size>(i);
    //                 const size_t flat = this->toIndex(indices);
    //                 const std::string s = format_value(this->data_[flat]);
    //                 std::cout << std::setw(static_cast<int>(fieldWidth)) << std::right << s;
    //                 if (i + 1 < shape_[dim]) std::cout << " ";
    //             }
    //             std::cout << " ]";
    //             return;
    //         }

    //         // 中间维度：打印子块
    //         print_indent(indent);
    //         std::cout << "[" << std::endl;
    //         for (size_t i = 0; i < shape_[dim]; ++i) {
    //             indices[dim] = static_cast<Size>(i);
    //             self(self, dim + 1, indices, indent + 2);
    //             if (i + 1 < shape_[dim]) std::cout << " ," << std::endl;
    //             else                      std::cout << std::endl;
    //         }
    //         print_indent(indent);
    //         std::cout << "]";
    //     };

    //     std::vector<Size> indices(shape_.size(), 0);
    //     print_recursive(print_recursive, 0, indices, 1);

    //     std::cout << std::endl << "}" << std::endl;
    // }

    template<typename T> void Tensor<T>::summary(int decimal, uint16_t base, uint16_t alignSize) const {
            using std::size_t;

            // 头部信息
            std::cout << "Tensor summary: ";
            std::cout << "Shape: [";
            for (size_t i = 0; i < shape_.size(); ++i) {
                std::cout << std::dec << shape_[i];
                if (i < shape_.size() - 1) std::cout << ", ";
            }
            std::cout << "], Dims:[" << shape_.size() << "], [base: ";
            if (base == 10) std::cout << "Dec";
            else if (base == 16) std::cout << "Hex";
            else if (base == 8)  std::cout << "Oct";
            else                 std::cout << "Dec";
            std::cout << ", alignSize: " << alignSize << "],  Data:{" << std::endl;

            // 空张量
            if (shape_.empty() || count_ == 0) {
                std::cout << "}" << std::endl;
                return;
            }

            // 数值格式化：按类型转换为字符串
            auto format_value = [&](const T& v) -> std::string {
                // 布尔：0/1
                if constexpr (std::is_same_v<T, bool>) {
                    return v ? "1" : "0";
                }
                // 浮点：智能格式（0 -> "0"，接近整数 -> "int"，其他去尾零）
                else if constexpr (std::is_floating_point_v<T>) {
                    double dv = static_cast<double>(v);
                    if (std::fabs(dv) < 1e-12) return "0";

                    // 四舍五入到 decimal 位小数
                    const double scale = std::pow(10.0, std::max(0, decimal));
                    double rounded = std::round(dv * scale) / scale;
                    if (std::fabs(rounded - std::llround(rounded)) < 1e-12) {
                        // 近整数，按整数输出
                        std::ostringstream oi;
                        oi << std::dec << static_cast<long long>(std::llround(rounded));
                        return oi.str();
                    }

                    // 固定小数位，再去尾零和尾点
                    std::ostringstream os;
                    os.setf(std::ios::fixed);
                    os << std::setprecision(std::max(0, decimal)) << rounded;
                    std::string s = os.str();
                    // 去掉尾随0
                    while (!s.empty() && s.back() == '0') s.pop_back();
                    // 去掉尾随小数点
                    if (!s.empty() && s.back() == '.') s.pop_back();
                    if (s.empty()) s = "0";
                    return s;
                }
                // 整型：按 base 打印，避免 char 显示为字符
                else if constexpr (std::is_integral_v<T>) {
                    using WiderSigned   = long long;
                    using WiderUnsigned = unsigned long long;
                    std::ostringstream os;
                    if (base == 16)      os << std::uppercase << std::hex;
                    else if (base == 8)  os << std::oct;
                    else                 os << std::dec;
                    if constexpr (std::is_signed_v<T>) os << static_cast<WiderSigned>(v);
                    else                                os << static_cast<WiderUnsigned>(v);
                    return os.str();
                }
                // 其他类型（不期望出现）
                else {
                    std::ostringstream os;
                    os << v;
                    return os.str();
                }
            };

            // 计算整体最大列宽，确保对齐
            size_t maxWidth = 0;
            for (size_t i = 0; i < count_; ++i) {
                const std::string s = format_value(data_[i]);
                if (s.size() > maxWidth) maxWidth = s.size();
            }
            const size_t fieldWidth = std::max<size_t>(alignSize, maxWidth);

            auto print_indent = [&](size_t n) {
                for (size_t i = 0; i < n; ++i) std::cout << ' ';
            };

            const size_t dims = shape_.size();
            std::vector<Size> idx(dims, 0);

            // 打印一行（最后一维）不自动换行，方便 2D 行末加逗号
            auto print_1d_row = [&](const std::vector<Size>& base_idx) {
                // base_idx 的前 dims-1 维固定，遍历最后一维
                for (size_t j = 0; j < shape_.back(); ++j) {
                    auto tmp = base_idx;
                    tmp.back() = static_cast<Size>(j);
                    size_t flat = this->toIndex(tmp);
                    const std::string s = format_value(this->data_[flat]);
                    std::cout << std::setw(static_cast<int>(fieldWidth)) << std::right << s;
                    if (j + 1 < shape_.back()) std::cout << " ";
                }
            };

            // 打印二维块：[ ... , \n ... , \n]
            auto print_2d_block = [&](size_t indent, std::vector<Size>& base_idx, size_t dim0) {
                // dim0 指当前是二维块的第一个维度索引位置
                // 约定二维块为 shape_[dim0] x shape_[dim0+1]
                print_indent(indent);
                std::cout << "[";
                for (size_t r = 0; r < shape_[dim0]; ++r) {
                    base_idx[dim0] = static_cast<Size>(r);
                    if (r == 0) {
                        // 第一行和左括号在同一行
                        print_1d_row(base_idx);
                    } else {
                        print_indent(indent + 1);
                        print_1d_row(base_idx);
                    }
                    if (r < shape_[dim0] - 1)
                        std::cout << " ," << std::endl;
                }
                print_indent(indent);
                std::cout << "]" << std::endl;
            };

            // 递归打印 >= 3 维：降到二维块打印
            std::function<void(size_t, size_t, std::vector<Size>&)> print_nd;
            print_nd = [&](size_t dim, size_t indent, std::vector<Size>& cur_idx) {
                if (dim + 2 == dims) {
                    // 剩下二维：打印一个二维块
                    print_2d_block(indent, cur_idx, dim);
                    return;
                }
                // 继续降维
                for (size_t i = 0; i < shape_[dim]; ++i) {
                    cur_idx[dim] = static_cast<Size>(i);
                    print_nd(dim + 1, indent, cur_idx);
                    if (i + 1 < shape_[dim]) {
                        // 块之间换行，不加逗号（符合你的示例）
                        std::cout << std::endl;
                    }
                }
            };

            if (dims == 1) {
                // 1维：不套中括号，直接一行
                print_indent(1);
                for (size_t i = 0; i < shape_[0]; ++i) {
                    idx[0] = static_cast<Size>(i);
                    const size_t flat = this->toIndex(idx);
                    const std::string s = format_value(this->data_[flat]);
                    std::cout << std::setw(static_cast<int>(fieldWidth)) << std::right << s;
                    if (i + 1 < shape_[0]) std::cout << " ";
                }
                std::cout << std::endl;
            }
            else if (dims == 2) {
                // 2维：单个二维块
                print_2d_block(1, idx, 0);
            }
            else {
                // 3维及以上：多个二维块
                print_nd(0, 1, idx);
            }

            std::cout << "}" << std::endl;
        }

    // template<typename T> void Tensor<T>::summary(uint16_t base, uint16_t alignSize, int float_precision) const {
    //     using std::size_t;

    //     // 头信息
    //     std::cout << "Tensor summary: ";
    //     std::cout << "Shape: [";
    //     for (size_t i = 0; i < shape_.size(); ++i) {
    //         std::cout << std::dec << shape_[i];
    //         if (i < shape_.size() - 1) std::cout << ", ";
    //     }
    //     std::cout << "], Dims:[" << shape_.size() << "], [base: ";
    //         if (base == 10) std::cout << "Dec";
    //     else if (base == 16) std::cout << "Hex";
    //     else if (base == 8)  std::cout << "Oct";
    //     else                 std::cout << "Dec";
    //     std::cout << ", alignSize: " << alignSize << "],  Data:{" << std::endl;

    //     if (shape_.empty() || count_ == 0) {
    //         std::cout << "}" << std::endl;
    //         return;
    //     }

    //     // 数值格式化：按类型转换为字符串（浮点用 float_precision）
    //     auto format_value = [&](const T& v) -> std::string {
    //         if constexpr (std::is_same_v<T, bool>) {
    //             return v ? "1" : "0";
    //         } else if constexpr (std::is_floating_point_v<T>) {
    //             double dv = static_cast<double>(v);
    //             const double scale = std::pow(10.0, std::max(0, float_precision));
    //             const double eps = 0.5 / scale;

    //             // 0 直接输出
    //             if (std::fabs(dv) < eps) return "0";

    //             // 四舍五入到 float_precision 位
    //             double rounded = std::round(dv * scale) / scale;

    //             // 近整数：输出整数
    //             if (std::fabs(rounded - std::llround(rounded)) < eps) {
    //                 std::ostringstream oi;
    //                 oi << std::dec << static_cast<long long>(std::llround(rounded));
    //                 return oi.str();
    //             }

    //             // 固定小数位，再去尾零和尾点
    //             std::ostringstream os;
    //             os.setf(std::ios::fixed);
    //             os << std::setprecision(std::max(0, float_precision)) << rounded;
    //             std::string s = os.str();
    //             while (!s.empty() && s.back() == '0') s.pop_back();
    //             if (!s.empty() && s.back() == '.') s.pop_back();
    //             if (s.empty()) s = "0";
    //             return s;
    //         } else if constexpr (std::is_integral_v<T>) {
    //             using WiderSigned   = long long;
    //             using WiderUnsigned = unsigned long long;
    //             std::ostringstream os;
    //             if (base == 16)      os << std::uppercase << std::hex;
    //             else if (base == 8)  os << std::oct;
    //             else                 os << std::dec;
    //             if constexpr (std::is_signed_v<T>) os << static_cast<WiderSigned>(v);
    //             else                                os << static_cast<WiderUnsigned>(v);
    //             return os.str();
    //         } else {
    //             std::ostringstream os;
    //             os << v;
    //             return os.str();
    //         }
    //     };

    //     // 计算最大列宽，确保对齐
    //     size_t maxWidth = 0;
    //     for (size_t i = 0; i < count_; ++i) {
    //         const std::string s = format_value(data_[i]);
    //         if (s.size() > maxWidth) maxWidth = s.size();
    //     }
    //     const size_t fieldWidth = std::max<size_t>(alignSize, maxWidth);

    //     auto print_indent = [&](size_t n) {
    //         for (size_t i = 0; i < n; ++i) std::cout << ' ';
    //     };

    //     const size_t dims = shape_.size();
    //     std::vector<Size> idx(dims, 0);

    //     // 将最后一维分组输出，避免一行过长导致观感混乱
    //     const size_t items_per_line = 12; // 如需每行6列，改成 6 即可
    //     auto print_last_dim_grouped = [&](std::vector<Size>& base_idx, size_t indent) {
    //         const size_t cols = shape_.back();
    //         print_indent(indent);
    //         std::cout << "[ ";
    //         size_t count_in_line = 0;
    //         for (size_t j = 0; j < cols; ++j) {
    //             base_idx.back() = static_cast<Size>(j);
    //             size_t flat = this->toIndex(base_idx);
    //             const std::string s = format_value(this->data_[flat]);
    //             std::cout << std::setw(static_cast<int>(fieldWidth)) << std::right << s;

    //             const bool has_next = (j + 1 < cols);
    //             if (has_next) std::cout << " ";

    //             count_in_line++;
    //             if (has_next && count_in_line == items_per_line) {
    //                 std::cout << " ," << std::endl;
    //                 print_indent(indent + 1);
    //                 count_in_line = 0;
    //             }
    //         }
    //         std::cout << " ]";
    //     };

    //     // 打印二维块：每行调用分组输出
    //     auto print_2d_block = [&](size_t indent, std::vector<Size>& base_idx, size_t dim0) {
    //         const size_t rows = shape_[dim0];
    //         for (size_t r = 0; r < rows; ++r) {
    //             base_idx[dim0] = static_cast<Size>(r);
    //             print_last_dim_grouped(base_idx, indent);
    //             if (r + 1 < rows) std::cout << " ," << std::endl;
    //             else              std::cout << std::endl;
    //         }
    //     };

    //     // 递归打印 >=3 维：降到二维块打印，块与块之间空行分隔（不加逗号）
    //     std::function<void(size_t, size_t, std::vector<Size>&)> print_nd;
    //     print_nd = [&](size_t dim, size_t indent, std::vector<Size>& cur_idx) {
    //         if (dim + 2 == dims) {
    //             print_2d_block(indent, cur_idx, dim);
    //             return;
    //         }
    //         for (size_t i = 0; i < shape_[dim]; ++i) {
    //             cur_idx[dim] = static_cast<Size>(i);
    //             print_nd(dim + 1, indent, cur_idx);
    //             if (i + 1 < shape_[dim]) {
    //                 std::cout << std::endl;
    //             }
    //         }
    //     };

    //     // 维度分支
    //     if (dims == 1) {
    //         // 1维：大括号内直接一行
    //         print_indent(1);
    //         for (size_t i = 0; i < shape_[0]; ++i) {
    //             idx[0] = static_cast<Size>(i);
    //             const size_t flat = this->toIndex(idx);
    //             const std::string s = format_value(this->data_[flat]);
    //             std::cout << std::setw(static_cast<int>(fieldWidth)) << std::right << s;
    //             if (i + 1 < shape_[0]) std::cout << " ";
    //         }
    //         std::cout << std::endl;
    //     } else if (dims == 2) {
    //         // 2维：每行 [ ... ]，行末加逗号
    //         print_2d_block(1, idx, 0);
    //     } else {
    //         // 3维及以上：多块二维输出
    //         print_nd(0, 1, idx);
    //     }

    //     std::cout << "}" << std::endl;
    // }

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
        for (size_t i = 0; i < count_; i++) {
            if (data_[i] < minVal) minVal = data_[i];
            if (data_[i] > maxVal) maxVal = data_[i];
        }
        return std::pair<T, T>(minVal, maxVal);
    }
    // 获取张量数据的最大、最小值的索引位置
    // template<typename T> std::pair<T, T> Tensor<T>::minMaxLoc() const { }

    // 获取张量的转置矩阵
    template<typename T> Tensor<T> Tensor<T>::transpose() const {
        Tensor<T> result(this->cols(), this->rows());
        for (size_t i = 0; i < this->rows(); ++i) {
            for (size_t j = 0; j < this->cols(); ++j) {
                result[{j, i}] = (*this)[{i, j}];
            }       
        }
        return result;
    }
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
        // size_t count = sizeof(T) * size;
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

#pragma region 静态函数
    // 静态函数：根据形状和布局计算步长
    template<typename T> Vec<Stride> Tensor<T>::calcStrides(const Vec<Size>& shape, MemoryLayout layout){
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

#pragma region 静态函数_矩阵计算
    // 张量矩阵乘法计算
    template<typename T> Tensor<T> Tensor<T>::mult(const Tensor<T>& left, const Tensor<T>& right) {
        if (left.empty() || right.empty()) throw std::runtime_error("Cannot perform Mult compute, The tensor data is empty.");
        if (left.cols() != right.rows()) throw std::runtime_error("Cannot perform Mult compute, The number of left columns is not equal to the number of right rows");
        Tensor<T> result(left.rows(), right.cols());
        // T* dstData = result.data();
        // T* leftData = result.data();
        // T* rightData = result.data();
        // 遍历 left 行
        for (size_t i = 0; i < left.rows(); ++i) {
            // 遍历 right 列
            for (size_t j = 0; j < right.cols(); ++j) {
                T value = T{0};   //计算第1列第1个值ef
                // 因为 left 列 和 right 行 相等，所以这里用k同时遍历 left 列 和 right 行，
                for (size_t k = 0; k < left.cols(); ++k) {
                    // 计算第1行第1列的值
                    value += left[{i, k}] * right[{k, j}];
                }
                // 放入结果
                result[{i, j}] = value;
            }
        }
        return result;
    }
    // 张量矩阵对数计算
    template<typename T> Tensor<T> Tensor<T>::log(const Tensor<T>& input) {
        Tensor<T> result = input.Clone(false);//(input.size());
        const T* src = input.data();
        T* dst = result.data();
        size_t n = input.size();

        for (size_t i = 0; i < n; ++i) {
            dst[i] = std::log(src[i]);
        }
        return result;
    }
    // 张量矩阵求和计算:计算张量中所有元素值的和
    template<typename T> T Tensor<T>::sum(const Tensor<T>& input) {
        Tensor<T> result = input.Clone(false);//(input.size());
        const T* ptr = input.data();
        T total = T{0};
        size_t n = input.size();
        for (size_t i = 0; i < n; ++i) {
            total += ptr[i];
        }
        return total;
    }
#pragma endregion

#pragma region 静态函数_数值限制
    // 张量数据裁剪：把超过边界的数据裁剪到边界范围内
    template <typename T> Tensor<T> Tensor<T>::clipToBounds(const Tensor<T>& input, const T minVal, const T maxVal) {
        Tensor<T> result = input.Clone(false);//(input.size());
        const T* src = input.data();
        T* dst = result.data();
        size_t n = input.size();

        for (size_t i = 0; i < n; ++i) {
            dst[i] = std::max(minVal, std::min(src[i], maxVal));
        }
        return result;
    }
    // 张量数据缩放：把张量数据整体缩放至指定范围
    template <typename T> Tensor<T> Tensor<T>::scaleToRange(const Tensor<T>& input, const T minVal, const T maxVal) {
        Tensor<T> result = input.Clone(false);//(input.size());
        const T* src = input.data();
        T* dst = result.data();
        size_t n = input.size();

        // 找到原始张量的 min/max
        T oldMin = std::numeric_limits<T>::max();
        T oldMax = std::numeric_limits<T>::lowest();
        for (size_t i = 0; i < n; ++i) {
            oldMin = std::min(oldMin, src[i]);
            oldMax = std::max(oldMax, src[i]);
        }

        // 避免除以零（如果所有值相同）
        if (oldMax == oldMin) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = (minVal + maxVal) / static_cast<T>(2);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                T norm = (src[i] - oldMin) / (oldMax - oldMin); // [0,1]
                dst[i] = minVal + norm * (maxVal - minVal);     // 映射到 [minVal,maxVal]
            }
        }

        return result;
    }
#pragma endregion


#pragma region 显示实例化模板对象
    // 显式实例化常用类型
    template class Tensor<bool>;        // Armadillo不支持bool类型
    template class Tensor<char>;        // Armadillo不支持bool类型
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
