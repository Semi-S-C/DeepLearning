#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>
#include <string>
#include <type_traits>
#include <functional>
// #include <armadillo>         // 高性能线性代数库，提供矩阵和向量运算

#include "../Utils/Types.hpp"

namespace SNN {

template<typename T> class Tensor{
private:
    Vec<Size> shape_;           // 张量形状
    Vec<Stride> strides_;       // 步长
    Device device_;             // 设备类型
    MemoryLayout layout_;       // 内存布局
    // Stride strides_;         // 步长
    //底层数据存储 : 使用Armadillo的Cube类型作为底层存储，提供：高效的内存管理, 优化的线性代数运算, 与BLAS/LAPACK的集成, 跨平台的数值计算支持
    // arma::Cube<T> data_;     // 底层数据存储
    T* data_ = nullptr;         // 数据指针
    Size count_ = 0;            // Tensor 中总元素数量
    // bool isNormalized_ = false; // 是否已归一化

public:
#pragma region 静态构造 
    // 创建对象，但不初始化数据
    static Tensor<T> Create(Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Create(Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Create(Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Create(const Vec<Size>& shape, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 将内存初始化为0
    static Tensor<T> Create(const T& value, Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Create(const T& value, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Create(const T& value, Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Create(const T& value, const Vec<Size>& shape, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 随机初始化: 生成标准正态分布（均值为 0，方差为 1）的 Tensor 数据
    static Tensor<T> Randn(const T& min, const T& max, Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Randn(const T& min, const T& max, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Randn(const T& min, const T& max, Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    static Tensor<T> Randn(const T& min, const T& max, const Vec<Size>& shape, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 对 Tensor 进行广播
    static Tensor<T> Broadcast(const Tensor<T>& t, Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // // 将内存初始化为0
    // static Tensor<T> Zero(Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);// { return Tensor<T>::Create(T{0}, size, device, layout); }
    // static Tensor<T> Zero(Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);// { return Tensor<T>::Create(T{0}, rows, cols, device, layout); }
    // static Tensor<T> Zero(Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);// { return Tensor<T>::Create(T{0}, channels, rows, cols, device, layout); }
    // // 将内存初始化为1
    // static Tensor<T> Ones(Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);// { return Tensor<T>::Create(T{1}, size, device, layout); }
    // static Tensor<T> Ones(Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);// { return Tensor<T>::Create(T{1}, rows, cols, device, layout); }
    // static Tensor<T> Ones(Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);// { return Tensor<T>::Create(T{1}, channels, rows, cols, device, layout); }
#pragma endregion

#pragma region 构造和析构
    // 析构函数：不显示指定(由编译器提供默认析构函数)，因为：类的所有成员都能自动管理资源，不需要自定义析构函数
    ~Tensor();
    // 默认构造函数
    Tensor() = default;
    // 显示构造函数: 创建向量形式的张量，如偏置项、一维卷积核等
    explicit Tensor(Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 
    explicit Tensor(Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 
    explicit Tensor(Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 从形状构造 张量
    explicit Tensor(const Vec<Size>& shapes, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 从形状和初始值构造 张量
    explicit Tensor(const T& value, const Vec<Size>& shapes, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);

    // 从形状和初始值构造 张量
    explicit Tensor(T* value, const Vec<Size>& shapes, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);

    // 对 Tensor 进行广播
    explicit Tensor(const Tensor<T>& input, Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 显示构造函数: 创建向量形式的张量，如偏置项、一维卷积核等
    // explicit Tensor(T* ptr, Size size, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    // 
    // explicit Tensor(T* ptr, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    //
    // explicit Tensor(T* ptr, Size channels, Size rows, Size cols, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);
    //
    // explicit Tensor(T* ptr, Vec<Size> shapes, Device device = Device::CPU, MemoryLayout layout = MemoryLayout::RowMajor);

    // 拷贝构造和移动构造
    Tensor<T>(const Tensor<T>& other) = delete;    // 禁用拷贝构造
    Tensor<T>(Tensor<T>&& other) noexcept;                  // 正确的移动构造
    // 拷贝赋值和移动赋值
    Tensor<T>& operator=(const Tensor<T>& other) = delete;  // 禁用拷贝赋值
    Tensor<T>& operator=(Tensor<T>&& other) noexcept;       // 正确的移动赋值
#pragma endregion

#pragma region 操作符重载
    // 元素访问 (单索引)
    T& operator[](Size index);
    // 元素访问 (多维索引)
    T& operator[](const Vec<Size>& indices);
    // 元素访问 (单索引) const 版
    const T& operator[](Size index) const;
    // 元素访问 (多维索引)
    const T& operator[](const Vec<Size>& indices) const;

    // 标量运算符 +
    Tensor<T> operator+(T scalar) const;
    // 标量运算符 +
    Tensor<T> operator-(T scalar) const;
    // 标量运算符 +
    Tensor<T> operator*(T scalar) const;
    // 标量运算符 +
    Tensor<T> operator/(T scalar) const;

    // 重载操作符 +
    Tensor<T> operator+(const Tensor<T>& other) const;
    // 重载操作符 -
    Tensor<T> operator-(const Tensor<T>& other) const;
    // 重载操作符 *
    Tensor<T> operator*(const Tensor<T>& other) const;
    // 重载操作符 /
    Tensor<T> operator/(const Tensor<T>& other) const;

    // 重载操作符 ==
    Tensor<bool> operator==(const Tensor<T>& other) const;
    // 重载操作符 !=
    Tensor<bool> operator!=(const Tensor<T>& other) const;
    // 重载操作符 >
    Tensor<bool> operator>(const Tensor<T>& other) const;
    // 重载操作符 >=
    Tensor<bool> operator>=(const Tensor<T>& other) const;
    // 重载操作符 <
    Tensor<bool> operator<(const Tensor<T>& other) const;
    // 重载操作符 <=
    Tensor<bool> operator<=(const Tensor<T>& other) const;
#pragma endregion

#pragma region 初始化函数
    // 将内存初始化为0
    void initData(const T& value);
    // 随机初始化: 生成标准正态分布（均值为 0，方差为 1）的 Tensor 数据
    void initData(const T& min, const T& max);
#pragma endregion

#pragma region 属性函数
    // 获取数据指针
    T* data();
    // 获取数据指针
    T* data() const;
    // 检查张量数据是否为空
    bool empty() const;
    // 获取张量中元素的总数: 用途：内存分配和管理; 循环遍历所有元素; 计算存储空间大小; 验证数据完整性
    Size size() const;
    // 获取张量的行数(高度维度): 在深度学习中的含义：对于图像数据：表示图像的高度(像素数); 对于权重矩阵：表示输入特征的维度; 对于特征图：表示特征图的高度
    Size rows() const;
    // 获取张量的列数(宽度维度): 在深度学习中的含义：对于图像数据：表示图像的宽度(像素数); 对于权重矩阵：表示输出特征的维度; 对于特征图：表示特征图的宽度
    Size cols() const;
    // 获取张量的通道数(深度维度): 在深度学习中的含义：对于RGB图像：通常为3(红、绿、蓝通道); 对于灰度图像：通常为1; 对于特征图：表示特征的数量或滤波器的数量; 对于卷积核：表示输入通道数或输出通道数
    Size channels() const;
    // 获取张量的 形状 信息
    Vec<Size> Shape() const;
    // 获取张量的 Device 信息
    Device Device() const;
    // 获取张量的 Layout 信息
    MemoryLayout Layout() const;

    // 获取张量的拷贝:[isCopyData: 是否复制张量数据]
    Tensor<T> Clone(bool isCopyData) const;
    // 打印张量数据内容 [base: 进制格式(默认10进制), 只支持8、10、16进制] [alignSize: 对齐格式(默认4位对齐)]
    void summary(int decimal = 5, uint16_t base = 10, uint16_t alignSize = 4) const;
    // //
    // Size planes() const;

    // 打印张量内容到控制台
    // void Summary();

    // 重新调整张量的形状
    // void Reshape(const std::vector<uint32_t>& shapes, bool row_major = false);
    // 将张量展平为一维向量形式
    // void Flatten(bool row_major = false);

    /**
     * @brief 获取底层数据的原始指针（可修改）
     * @return 指向数据起始位置的指针
     * 
     * 提供对底层内存的直接访问，用于：
     * - 高性能的批量数据操作
     * - 与C风格API的接口
     * - SIMD指令的优化实现
     * - 内存拷贝操作
     * 
     * 注意：使用原始指针需要确保内存安全，避免越界访问
     */
    // T* raw_ptr();

    /**
     * @brief 获取底层数据的原始指针（只读）
     * @return 指向数据起始位置的常量指针
     * 
     * 常量版本的raw_ptr()，用于只读访问
     * 适用于数据读取、序列化、校验等操作
     */
    // const T* raw_ptr() const;

    /**
     * @brief 获取带偏移量的原始指针（可修改）
     * @param offset 从起始位置的偏移量
     * @return 指向偏移位置的指针
     * 
     * 允许直接访问张量中的任意位置，用于：
     * - 分块处理大型张量
     * - 实现滑动窗口操作
     * - 优化的循环展开
     * - 并行处理中的数据分割
     */
    // T* raw_ptr(size_t offset);

    /**
     * @brief 获取带偏移量的原始指针（只读）
     * @param offset 从起始位置的偏移量
     * @return 指向偏移位置的常量指针
     */
    // const T* raw_ptr(size_t offset) const;
#pragma endregion

#pragma region 数据访问
    // 通过三维坐标获取元素引用（可修改）
    // T& at(Size channel, Size row, Size col);

    // // 设置张量的数据内容
    // void setData(const arma::Cube<T>& data);
    // // 获取底层Armadillo立方体数据的常量引用
    // const arma::Cube<T>& data() const;
    // // 获取指定通道的二维矩阵切片（可修改）
    // arma::Mat<T>& slice(uint32_t channel);


    // // 通过线性偏移量获取元素的可修改引用
    // T& index(Size offset);
    // // 通过线性偏移量获取元素的可修改引用
    // const T index(Size offset) const;

    // // 获取数据指针
    // T* data();
    // const T* data() const;
    // // 获取总元素数
    // size_t getTotalElements() const;
#pragma endregion

#pragma region 迭代器
    // // 非常量版本的迭代器 begin 函数:返回指向第一个元素位置的可修改迭代器 [1.返回类型：可修改元素的迭代器） 2.调用条件：只能在 非常量对象 上调用]
    // TensorIterator<T> begin();
    // // 常量版本的迭代器 begin 函数:返回只读迭代器，const 限定的是成员函数begin()本身，表示该函数不会修改调用它的Tensor<T>对象的状态‌ const T限定的是T本身，表示不能修改T对象的状态
    // TensorIterator<const T> begin() const;
    // // 非常量版本的迭代器 end 函数:返回指向"末尾之后"位置的可修改迭代器 [1.返回类型：可修改元素的迭代器 2.调用条件：只能在 非常量对象 上调用]
    // TensorIterator<T> end();
    // TensorIterator<const T> end() const;
#pragma endregion

#pragma region 功能函数
    // 获取张量数据的最大、最小值
    std::pair<T, T> minMax() const;
    // 获取张量数据的最大、最小值的索引位置
    // std::pair<T, T> minMaxLoc() const;

    // // 广播
    // Tensor<T> broadcast() const;

    // 获取张量的转置矩阵
    Tensor<T> transpose() const;
#pragma endregion

private:
#pragma region 辅助函数
    // 分配内存：[size: 分配大小] [alignment: 对齐要求] [return: 内存指针] [描述: 分配指定大小和对齐的内存块]
    T* allocate(size_t size, size_t alignment = alignof(std::max_align_t)) ;
    // 释放内存：[ptr: 内存指针] [描述: 释放之前分配的内存块]
    void deallocate(T* ptr) noexcept;


    // 将内存初始化为0
    void Zero(T* ptr, std::size_t count);
    // 将内存初始化为1
    void Ones(T* ptr, std::size_t count);
    // 检查对齐要求：[alignment: 对齐值] [return: 是否有效] [描述: 检查对齐值是否为2的幂]
    bool isPowerOfTwo(size_t alignment) noexcept;

    // 计算多维索引对应的线性索引
    Size toIndex(const Vec<Size>& indices) const;

#pragma endregion


public:
#pragma region 静态函数
    // 静态函数：根据形状和布局计算步长
    static Vec<Stride> calcStrides(const Vec<Size>& shape, MemoryLayout layout);
#pragma endregion

#pragma region 静态函数_矩阵计算
    // 张量矩阵乘法计算
    static Tensor<T> mult(const Tensor<T>& left, const Tensor<T>& right);
    // 张量矩阵对数计算
    static Tensor<T> log(const Tensor<T>& input);
    // 张量矩阵求和计算:计算张量中所有元素值的和
    static T sum(const Tensor<T>& input);

   
#pragma endregion

#pragma region 静态函数_数值限制
    // 张量数据裁剪：把超过边界的数据裁剪到边界范围内
    static Tensor<T> clipToBounds(const Tensor<T>& input, const T minVal, const T maxVal);
    // 张量数据缩放：把张量数据整体缩放至指定范围
    static Tensor<T> scaleToRange(const Tensor<T>& input, const T minVal, const T maxVal);
#pragma endregion


    
};


}