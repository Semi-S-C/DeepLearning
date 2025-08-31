
#include <gtest/gtest.h>
#include <glog/logging.h>

// 初始化glog日志系统
void initializeLogging() {
    google::InitGoogleLogging("SNN_Test");
    google::SetLogDestination(google::GLOG_INFO, "log/test_info_");
    google::SetLogDestination(google::GLOG_WARNING, "log/test_warning_");
    google::SetLogDestination(google::GLOG_ERROR, "log/test_error_");
    // FLAGS_alsologtostderr = true; // 同时输出到控制台
    FLAGS_colorlogtostderr = true; // 彩色输出
}

int main(int argc, char** argv) {
    // 初始化日志系统
    initializeLogging();
    
    // 初始化Google Test
    ::testing::InitGoogleTest(&argc, argv);
    
    LOG(INFO) << "=== SNN 库测试开始 ===";
    
    // 运行所有测试
    int result = RUN_ALL_TESTS();
    
    LOG(INFO) << "=== SNN 库测试结束 ===";
    
    // 清理日志系统
    google::ShutdownGoogleLogging();
    
    return result;
}