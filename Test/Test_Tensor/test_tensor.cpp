// #include <glog/logging.h>
// #include <gtest/gtest.h>
// #include <vector>
// #include <numeric>
// #include <algorithm>
// #include <stdexcept>

// #include "../../Include/Tensor/Tensor.hpp"

// using namespace SNN;

// // 构造与尺寸属性 + 静态构造 Create
// TEST(Tensor, ConstructAndSize) {
//     // 1D
//     Tensor<int32_t> v1 = Tensor<int32_t>::Create(int32_t{0}, 6);
//     EXPECT_FALSE(v1.empty());
//     EXPECT_EQ(v1.size(), 6u);
//     EXPECT_EQ(v1.channels(), 1u);
//     EXPECT_EQ(v1.rows(), 1u);
//     EXPECT_EQ(v1.cols(), 6u);

//     // 2D (ctor)
//     Tensor<float> m1(2, 3);
//     EXPECT_EQ(m1.size(), 6u);
//     EXPECT_EQ(m1.channels(), 1u);
//     EXPECT_EQ(m1.rows(), 2u);
//     EXPECT_EQ(m1.cols(), 3u);

//     // 3D (ctor)
//     Tensor<double> t1(2, 3, 4);
//     EXPECT_EQ(t1.size(), 24u);
//     EXPECT_EQ(t1.channels(), 2u);
//     EXPECT_EQ(t1.rows(), 3u);
//     EXPECT_EQ(t1.cols(), 4u);

//     // Create 重载
//     auto v2 = Tensor<int32_t>::Create(int32_t{5}, 2u);
//     EXPECT_EQ(v2.size(), 2u);
//     for (size_t i = 0; i < v2.size(); ++i) EXPECT_EQ(v2[i], 5);

//     auto m2 = Tensor<float>::Create(1.5f, 2u, 3u);
//     EXPECT_EQ(m2.size(), 6u);
//     for (size_t i = 0; i < m2.size(); ++i) EXPECT_FLOAT_EQ(m2[i], 1.5f);

//     Vec<Size> shp{2,3,4};
//     auto t2 = Tensor<double>::Create(0.0, shp);
//     EXPECT_EQ(t2.size(), 24u);
// }

// // 固定值初始化与范围随机初始化（浮点、整数、布尔）+ Randn
// TEST(Tensor, InitDataVariants) {
//     // 固定值
//     Tensor<float> f = Tensor<float>::Create(0.0f, 2, 3);
//     f.initData(3.14f);
//     for (size_t i = 0; i < f.size(); ++i) {
//         EXPECT_FLOAT_EQ(f[i], 3.14f);
//     }

//     // 整型范围
//     Tensor<int32_t> i32(2, 2, 2);
//     i32.initData(10, 20);
//     for (size_t i = 0; i < i32.size(); ++i) {
//         EXPECT_GE(i32[i], 10);
//         EXPECT_LE(i32[i], 20);
//     }

//     // 浮点范围
//     Tensor<double> d(3);
//     d.initData(0.5, 1.5);
//     for (size_t i = 0; i < d.size(); ++i) {
//         EXPECT_GE(d[i], 0.5);
//         EXPECT_LE(d[i], 1.5);
//     }

//     // 布尔：统一填充
//     Tensor<bool> b1 = Tensor<bool>::Create(bool{false}, 5);
//     b1.initData(true, true);
//     for (size_t i = 0; i < b1.size(); ++i) {
//         EXPECT_TRUE(b1[i]);
//     }

//     // 布尔：随机（仅验证取值域）
//     Tensor<bool> b2(2, 2, 2);
//     b2.initData(false, true);
//     for (size_t i = 0; i < b2.size(); ++i) {
//         EXPECT_TRUE(b2[i] == false || b2[i] == true);
//     }

//     // Randn 静态构造
//     auto r1 = Tensor<float>::Randn(-1.0f, 1.0f, 10u);
//     EXPECT_EQ(r1.size(), 10u);
//     for (size_t i = 0; i < r1.size(); ++i) {
//         EXPECT_GE(r1[i], -1.0f);
//         EXPECT_LE(r1[i], 1.0f);
//     }

//     auto r2 = Tensor<int32_t>::Randn(5, 9, 2u, 3u);
//     EXPECT_EQ(r2.size(), 6u);
//     for (size_t i = 0; i < r2.size(); ++i) {
//         EXPECT_GE(r2[i], 5);
//         EXPECT_LE(r2[i], 9);
//     }
// }

// // 标量与逐元素算术
// TEST(Tensor, ArithmeticOps) {
//     Tensor<float> a = Tensor<float>::Create(2.0f, 2, 2);
//     Tensor<float> b = Tensor<float>::Create(5.0f, 2, 2);

//     // 标量
//     Tensor<float> a_add = a + 1.0f;
//     Tensor<float> a_sub = a - 1.0f;
//     Tensor<float> a_mul = a * 3.0f;
//     Tensor<float> a_div = a / 2.0f;

//     for (size_t i = 0; i < a.size(); ++i) {
//         EXPECT_FLOAT_EQ(a_add[i], 3.0f);
//         EXPECT_FLOAT_EQ(a_sub[i], 1.0f);
//         EXPECT_FLOAT_EQ(a_mul[i], 6.0f);
//         EXPECT_FLOAT_EQ(a_div[i], 1.0f);
//     }

//     // 逐元素
//     Tensor<float> c = a + b; // 2 + 5
//     Tensor<float> d = b - a; // 5 - 2
//     Tensor<float> e = a * b; // 2 * 5
//     Tensor<float> g = b / a; // 5 / 2

//     for (size_t i = 0; i < a.size(); ++i) {
//         EXPECT_FLOAT_EQ(c[i], 7.0f);
//         EXPECT_FLOAT_EQ(d[i], 3.0f);
//         EXPECT_FLOAT_EQ(e[i], 10.0f);
//         EXPECT_FLOAT_EQ(g[i], 2.5f);
//     }
// }

// // 比较运算
// TEST(Tensor, CompareOps) {
//     Tensor<int32_t> x = Tensor<int32_t>::Create(int32_t{3}, 2, 3);
//     Tensor<int32_t> y = Tensor<int32_t>::Create(int32_t{5}, 2, 3);

//     auto eq = (x == x);
//     auto ne = (x != x);
//     auto lt = (x < y);
//     auto ge = (y >= x);

//     for (size_t i = 0; i < x.size(); ++i) {
//         EXPECT_TRUE(eq[i]);
//         EXPECT_FALSE(ne[i]);
//         EXPECT_TRUE(lt[i]);
//         EXPECT_TRUE(ge[i]);
//     }
// }

// // 多维索引与步长计算 + 布局一致性
// TEST(Tensor, IndexingAndStrides) {
//     // 行主序 strides: shape {2,3,4} -> {12,4,1}
//     std::vector<Size> shape = {2,3,4};
//     auto rm = Tensor<int32_t>::calcStrides(shape, MemoryLayout::RowMajor);
//     ASSERT_EQ(rm.size(), 3u);
//     EXPECT_EQ(rm[0], 12);
//     EXPECT_EQ(rm[1], 4);
//     EXPECT_EQ(rm[2], 1);

//     // 列主序 strides: {1,2,6}
//     auto cm = Tensor<int32_t>::calcStrides(shape, MemoryLayout::ColumnMajor);
//     ASSERT_EQ(cm.size(), 3u);
//     EXPECT_EQ(cm[0], 1);
//     EXPECT_EQ(cm[1], 2);
//     EXPECT_EQ(cm[2], 6);

//     // 真实张量索引验证（行主序）
//     Tensor<int32_t> t(2, 3, 4);
//     Vec<Size> idx1{0,0,0};
//     Vec<Size> idx2{1,2,3};
//     t[idx1] = 7;
//     t[idx2] = 9;
//     EXPECT_EQ(t[idx1], 7);
//     EXPECT_EQ(t[idx2], 9);
// }

// // Clone、属性 Device/Layout、minMax、异常
// TEST(Tensor, ClonePropsMinMaxAndExceptions) {
//     // Clone
//     Tensor<float> a = Tensor<float>::Create(2.0f, 2, 2);
//     a[0] = 0.5f; a[1] = -1.0f; a[2] = 7.0f; a[3] = 3.0f;

//     auto copyMeta = a.Clone(false);
//     EXPECT_EQ(copyMeta.size(), a.size());
//     EXPECT_EQ(copyMeta.Shape(), a.Shape());
//     EXPECT_EQ(static_cast<int>(copyMeta.Device()), static_cast<int>(a.Device()));
//     EXPECT_EQ(static_cast<int>(copyMeta.Layout()), static_cast<int>(a.Layout()));
//     // 数据未复制
//     EXPECT_NE(&copyMeta[0], &a[0]);

//     auto copyData = a.Clone(true);
//     for (size_t i = 0; i < a.size(); ++i) EXPECT_FLOAT_EQ(copyData[i], a[i]);

//     // minMax
//     auto p = a.minMax();
//     EXPECT_FLOAT_EQ(p.first, -1.0f);
//     EXPECT_FLOAT_EQ(p.second, 7.0f);

//     // 空张量 minMax 抛出异常
//     Tensor<int32_t> empty = Tensor<int32_t>::Create(0u);
//     EXPECT_THROW({ auto mm = empty.minMax(); (void)mm; }, std::runtime_error);

//     // 异常：索引维度不匹配 / 越界
//     Tensor<int32_t> t(2, 2);
//     Vec<Size> wrongDims{0};
//     EXPECT_THROW({ int v = t[wrongDims]; (void)v; }, std::out_of_range);
//     Vec<Size> outIdx{2,0};
//     EXPECT_THROW({ int v = t[outIdx]; (void)v; }, std::out_of_range);
// }

// // 复合场景
// TEST(Tensor, ExampleScenario) {
//     Tensor<float> t1 = Tensor<float>::Create(1.0f, 3, 224, 224);
//     Tensor<float> t2 = Tensor<float>::Create(2.0f, 3, 224, 224);
//     Tensor<float> t3 = t1 + t2; // 3.0
//     Tensor<float> t4 = Tensor<float>::Create(3.0f, 3, 224, 224);
//     Tensor<bool> t5 = Tensor<bool>::Create(true, 3, 224, 224);

//     auto cmp = (t3 == t4);
//     for (size_t i = 0; i < cmp.size(); ++i) {
//         EXPECT_TRUE(cmp[i]);
//         EXPECT_EQ(cmp[i], t5[i]);
//     }
// }

