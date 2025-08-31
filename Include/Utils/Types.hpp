#pragma once

#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>
#include <string>
#include <type_traits>
#include <functional>
#include <memory>

using namespace std;

namespace SNN {

#pragma region 基础类型别名
using u8 =  uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

using s8 =  int8_t;
using s16 = int16_t;
using s32 = int32_t;
using s64 = int64_t;

// using f16 = float;
using f32 = float;
using f64 = double;

// constexpr u64 u64_invalid_id(0xffff' ffff' ffff' ffffui64);


// 尺寸类型，使用size_t确保能处理大型张量
using Size = std::size_t;
// 索引类型，支持负数索引
using Index = std::ptrdiff_t;
// 步长类型
using Stride = std::ptrdiff_t;
// 偏移类型
using Offset = std::ptrdiff_t;
// 容器类型
template<typename T> using Vec = std::vector<T>;

// 在 C++ 中，智能指针主要由标准库 <memory> 提供，主要有以下几种类型，每种都有不同的用途和所有权语义：
// std::unique_ptr : [特点：独占所有权，不能被复制，只能被移动。] [用途：确保同一时间只有一个智能指针拥有资源，资源在智能指针析构时自动释放。] [场景：资源的唯一所有者，如动态分配的对象。]
// std::shared_ptr: [特点：共享所有权，多个 shared_ptr 可以指向同一个对象，通过引用计数管理资源生命周期。] [用途：当资源需要在多个地方共享且自动释放时使用。] [场景：对象生命周期由多个模块共享管理。]
// std::weak_ptr: [特点：不改变 shared_ptr 的引用计数，防止循环引用。] [用途：与 shared_ptr 配合使用，用于观察资源而不影响其生命周期。] [场景：打破 shared_ptr 的循环引用问题。]

// 智能指针
template <typename T> using uptr = std::unique_ptr<T>;
template <typename T> using sptr = std::shared_ptr<T>;
template <typename T> using wptr = std::weak_ptr<T>;

template <typename T> using vecuptr = std::vector<std::unique_ptr<T>>;
template <typename T> using vecsptr = std::vector<std::shared_ptr<T>>;
template <typename T> using vecwptr = std::vector<std::weak_ptr<T>>;

// 智能指针创建
template <typename T, typename... Args> uptr<T> make_uptr(Args&&... args) { return std::make_unique<T>(std::forward<Args>(args)...); }
template <typename T, typename... Args> sptr<T> make_sptr(Args&&... args) { return std::make_shared<T>(std::forward<Args>(args)...); }
template <typename T> wptr<T> make_wptr(const sptr<T>& sp) { return wptr<T>(sp); } // 修复：Wptr -> wptr
// 将 weak_ptr 安全地提升为 shared_ptr
template <typename T> sptr<T> lock_wptr(const wptr<T>& wp) { return wp.lock(); } // 可能返回空的 shared_ptr

// template <typename T, template<typename> class Up = std::unique_ptr>
// template <typename T, template<typename> class Sp = std::shared_ptr>
#pragma endregion

#pragma region 数据类型
// 支持的数据类型枚举
enum class Type : uint8_t {
    // Unknown = -1,    // 未知数据类型（使用默认类型）
    Float32 = 0,    // 32位浮点数（默认类型）
    Float64 = 1,    // 64位浮点数
    Int32 = 2,      // 32位有符号整数
    Int64 = 3,      // 64位有符号整数
    Int16 = 4,      // 16位有符号整数
    Int8 = 5,       // 8位有符号整数
    UInt32 = 6,     // 32位无符号整数
    UInt64 = 7,     // 64位无符号整数
    UInt16 = 8,     // 16位无符号整数
    UInt8 = 9,      // 8位无符号整数
    Bool = 10,      // 布尔类型
    Float16 = 11,   // 16位浮点数（半精度）
    BFloat16 = 12,  // Brain Float 16
    Complex64 = 13, // 64位复数
    Complex128 = 14 // 128位复数
};
// 获取数据类型的字节大小
constexpr Size getSize(Type type) {
    switch(type) {
    case Type::Float32: return sizeof(float);
    case Type::Float64: return sizeof(double);
    case Type::Int32: return sizeof(int32_t);
    case Type::Int64: return sizeof(int64_t);
    case Type::Int16: return sizeof(int16_t);
    case Type::Int8: return sizeof(int8_t);
    case Type::UInt32: return sizeof(uint32_t);
    case Type::UInt64: return sizeof(uint64_t);
    case Type::UInt16: return sizeof(uint16_t);
    case Type::UInt8: return sizeof(uint8_t);
    case Type::Bool: return sizeof(bool);
    case Type::Float16: return 2;
    case Type::BFloat16: return 2;
    case Type::Complex64: return 8;
    case Type::Complex128: return 16;
    default: return 0;
    }
}
// 获取数据类型的字符串表示
constexpr const char* toString(Type type){
    switch(type) {
    case Type::Float32: return "Float32";
    case Type::Float64: return "Float64";
    case Type::Int32: return "Int32";
    case Type::Int64: return "Int64";
    case Type::Int16: return "Int16";
    case Type::Int8: return "Int8";
    case Type::UInt32: return "UInt32";
    case Type::UInt64: return "UInt64";
    case Type::UInt16: return "UInt16";
    case Type::UInt8: return "UInt8";
    case Type::Bool: return "Bool";
    case Type::Float16: return "Float16";
    case Type::BFloat16: return "BFloat16";
    case Type::Complex64: return "Complex64";
    case Type::Complex128: return "Complex128";
    default: return "Unknown";
    }
}

// 支持的设备类型
enum class Device : uint8_t {
    CPU = 0,        // CPU设备
    CUDA = 1,       // NVIDIA CUDA设备
    OpenCL = 2,     // OpenCL设备
    Metal = 3,      // Apple Metal设备
    Vulkan = 4,     // Vulkan计算设备
    Custom = 255    // 自定义设备
};

// 获取设备类型的字符串表示
constexpr const char* toString(Device device) {
    switch (device) {
    case Device::CPU: return "CPU";
    case Device::CUDA: return "CUDA";
    case Device::OpenCL: return "OpenCL";
    case Device::Metal: return "Metal";
    case Device::Vulkan: return "Vulkan";
    case Device::Custom: return "Custom";
    default: return "Unknown";
    }
}

// 内存布局类型
enum class MemoryLayout : uint8_t {
    RowMajor = 0,    // 行主序（C风格）
    ColumnMajor = 1, // 列主序（Fortran风格）
    Custom = 255     // 自定义布局
};

// 获取内存布局的字符串表示
constexpr const char* toString(MemoryLayout layout) {
    switch (layout) {
    case MemoryLayout::RowMajor: return "RowMajor";
    case MemoryLayout::ColumnMajor: return "ColumnMajor";
    case MemoryLayout::Custom: return "Custom";
    default: return "Unknown";
    }
}
#pragma endregion

#pragma region 类型判断
// template<typename T, typename T2> bool isTypeof();

#pragma endregion

#pragma region 类型特征和工具

// 检查类型是否为浮点数
template<typename T> struct IsFloat : std::is_floating_point<T> {};
// 检查类型是否为整数
template<typename T> struct IsInt : std::is_integral<T> {};
// 检查类型是否为复数
template<typename T> struct IsComplex : std::false_type {};

// 获取C++类型对应的DataType - 使用模板特化
template<typename T> struct TypeHelper { static_assert(sizeof(T) == 0, "Unsupported type"); };
// 特化各种类型
template<> struct TypeHelper<float> { static constexpr Type value = Type::Float32; };
template<> struct TypeHelper<double> { static constexpr Type value = Type::Float64; };
template<> struct TypeHelper<int32_t> { static constexpr Type value = Type::Int32; };
template<> struct TypeHelper<int64_t> { static constexpr Type value = Type::Int64; };
template<> struct TypeHelper<int16_t> { static constexpr Type value = Type::Int16; };
template<> struct TypeHelper<uint32_t> { static constexpr Type value = Type::UInt32; };
template<> struct TypeHelper<uint64_t> { static constexpr Type value = Type::UInt64; };
template<> struct TypeHelper<uint16_t> { static constexpr Type value = Type::UInt16; };
// 使用基础类型而不是类型别名来避免重复定义
template<> struct TypeHelper<unsigned char> { static constexpr Type value = Type::UInt8; };
template<> struct TypeHelper<signed char> { static constexpr Type value = Type::Int8; };
template<> struct TypeHelper<char> { static constexpr Type value = Type::Int8; };
template<> struct TypeHelper<bool> { static constexpr Type value = Type::Bool; };

template<typename T> constexpr Type toType() { return TypeHelper<T>::value; }
#pragma endregion
        

#pragma region 智能指针类型别名
        // // 前向声明
        // class MemoryPool;
        // class DeviceManager;
        // class TensorConfig;

        // // 智能指针类型别名
        // using MemoryPoolPtr = std::shared_ptr<MemoryPool>;
        // using DeviceManagerPtr = std::shared_ptr<DeviceManager>;
        // using TensorConfigPtr = std::shared_ptr<TensorConfig>;
#pragma endregion

#pragma region 容器类型别名
        // // 形状类型
        // using Shape = std::vector<size_type>;
        // // 步长类型
        // using Strides = std::vector<stride_type>;
        // // 索引类型
        // using Indices = std::vector<index_type>;
#pragma endregion

#pragma region 函数类型别名
        // // 内存释放函数类型
        // using MemoryDeleter = std::function<void(void*)>;
        // // 设备同步函数类型
        // using DeviceSyncFunc = std::function<void()>;
        // // 错误回调函数类型
        // using ErrorCallback = std::function<void(const std::string&)>;
#pragma endregion

#pragma region 常量定义
// 内存对齐字节数（支持AVX-512）
constexpr Size MEMORY_ALIGNMENT = 64;
// 默认内存池块大小（64MB）
constexpr Size DEFAULT_MEMORY_POOL_SIZE = 64 * 1024 * 1024;
// 最大张量维度数
constexpr Size MAX_TENSOR_DIMS = 8;
// 默认线程数（0表示使用硬件线程数）
constexpr int DEFAULT_NUM_THREADS = 0;
#pragma endregion

}