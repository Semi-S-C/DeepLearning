# 最小版本要求
cmake_minimum_required(VERSION 3.20)

# 指定C++和C的编译器版本
if(WIN32)
    set(CMAKE_C_COMPILER "C:/Programs/mingw64/bin/gcc.exe")
    set(CMAKE_CXX_COMPILER "C:/Programs/mingw64/bin/g++.exe")
else()
    set(CMAKE_C_COMPILER "gcc")
    set(CMAKE_CXX_COMPILER "g++")
endif()

# 设置包管理工具 vcpkg 三元组命令：
set(VCPKG_TARGET_TRIPLET "x64-mingw-dynamic")
# 设置包管理工具 vcpkg 的工具链路径
set(CMAKE_TOOLCHAIN_FILE "C:/Programs/Tools/vcpkg/scripts/buildsystems/vcpkg.cmake")

# 定义项目名称、版本和语言
project(Kits VERSION 1.0.0 LANGUAGES CXX C)

# 强制要求C++17标准，不允许编译器降级
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 导出编译命令到 compile_commands.json, 这对 IDE 智能踢死、静态分析工具和代码导航非常有用
# 现代开发工具如 clangd,VS Code 等都依赖此文件提供准确的代码分析
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 设置项目根目录路径，供子模块使用，其他 CMakeLists.txt 文件可以通过此变量引用项目根目录
set(DIR_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

# ============================================================================
# 第三方依赖库管理
# ============================================================================
# Google日志分析
find_package(glog REQUIRED)

# Google测试框架
find_package(GTest REQUIRED)

# 在 CMake 构建的 build 目录下 定义子目录 log，用于存放测试日志文件
set(DIR_LOG ${CMAKE_BINARY_DIR}/log)
# 创建 log 目录
file(MAKE_DIRECTORY ${DIR_LOG})

# ============================================================================
# 源文件管理
# ============================================================================
# 源文件收集：使用 aux_source_directory 只会收集指定目录下的文件，不会遍历子目录
aux_source_directory(${DIR_ROOT}/Source/Utils DIR_Utils)
aux_source_directory(${DIR_ROOT}/Source/Tensor DIR_Tensor)
aux_source_directory(${DIR_ROOT}/Source/Layer DIR_Layer)
aux_source_directory(${DIR_ROOT}/Source/Loss DIR_Loss)
aux_source_directory(${DIR_ROOT}/Source/Optimizer DIR_Optimizer)
aux_source_directory(${DIR_ROOT}/Source/Graph DIR_Graph)
aux_source_directory(${DIR_ROOT}/Source/Network DIR_Network)
aux_source_directory(${DIR_ROOT}/Source/Dataset DIR_Dataset)

# 收集测试源文件
aux_source_directory(${DIR_ROOT}/Test DIR_Test)
aux_source_directory(${DIR_ROOT}/Test/Test_Utils DIR_Test_Utils)
aux_source_directory(${DIR_ROOT}/Test/Test_Tensor DIR_Test_Tensor)
aux_source_directory(${DIR_ROOT}/Test/Test_Layer DIR_Test_Layer)
aux_source_directory(${DIR_ROOT}/Test/Test_Loss DIR_Test_Loss)
aux_source_directory(${DIR_ROOT}/Test/Test_Optimizer DIR_Test_Optimizer)
aux_source_directory(${DIR_ROOT}/Test/Test_Graph DIR_Test_Graph)
aux_source_directory(${DIR_ROOT}/Test/Test_Network DIR_Test_Network)
aux_source_directory(${DIR_ROOT}/Test/Test_Dataset DIR_Test_Dataset)

# ============================================================================
# 构建目标: 构建库，包含头文件，链接依赖库, 构建.exe文件，包含头文件，链接依赖库
# =========================================================================

# 1. 静态库构建：用于静态链接，减少运行时依赖
add_library(SNN_Static STATIC 
    ${DIR_Utils}
    ${DIR_Tensor}
    ${DIR_Layer}
    ${DIR_Loss}
    ${DIR_Optimizer}
    ${DIR_Graph}
    ${DIR_Network}
    ${DIR_Dataset}
)

# 设置静态库的头文件搜索路径(必须在构建目标创建之后)：设置头文件搜索路径，编译器会在这些目录下搜索源文件中所依赖的头文件
target_include_directories(SNN_Static PUBLIC ${DIR_ROOT}/Include)
# 链接第三方库到静态库 (必须在构建目标创建之后)
target_link_libraries(SNN_Static PUBLIC glog::glog)

# 3. 构建可执行文件：用于单元测试
add_executable(SNN_Test 
    ${DIR_Test}
    ${DIR_Test_Utils}
    ${DIR_Test_Tensor}
    ${DIR_Test_Layer}
    ${DIR_Test_Loss}
    ${DIR_Test_Optimizer}
    ${DIR_Test_Graph}
    ${DIR_Test_Network}
    ${DIR_Test_Dataset}
)
# 链接库和测试框架到测试程序 (必须在构建目标创建之后)
target_link_libraries(SNN_Test PRIVATE 
    SNN_Static  # 使用静态库进行测试
    glog::glog   # 虽然在 SNN_Static 中已经链接了glog::glog,但因为在这里使用的是 PRIVATE，因此需要显示链接
    GTest::gtest
    # GTest::gtest_main #只链接程序，不创建main函数
)

# ============================================================================
# gprof 支持（可选）
# ============================================================================
option(ENABLE_GPROF "Enable gprof profiling support (-pg)" OFF)

if(ENABLE_GPROF)
    message(STATUS "gprof profiling enabled: compiling with -pg")
    # 编译和链接都需要 -pg
    target_compile_options(SNN_Static PRIVATE -pg)
    target_compile_options(SNN_Test PRIVATE -pg)
    target_link_options(SNN_Static PRIVATE -pg)
    target_link_options(SNN_Test PRIVATE -pg)
endif()

# 自定义目标：运行测试生成 gmon.out
add_custom_target(run_snn_test
    COMMAND $<TARGET_FILE:SNN_Test>
    DEPENDS SNN_Test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running SNN_Test to produce gmon.out"
)

# 自定义目标：使用 gprof 生成分析报告
add_custom_target(gprof_report
    COMMAND ${CMAKE_COMMAND} -E echo "Generating gprof report -> gprof_analysis.txt"
    COMMAND gprof $<TARGET_FILE:SNN_Test> gmon.out > gprof_analysis.txt
    DEPENDS SNN_Test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running gprof on SNN_Test + gmon.out"
)

# 设置默认构建类型为Debug（如果未指定）
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build." FORCE)
endif()

# Debug 版本编译选项
set(DEBUG_COMPILE_OPTIONS
    -g3            # 生成最详细的调试信息（包括宏定义）
    -O0            # 完全不优化，保证调试时变量值准确
    -DDEBUG        # 定义DEBUG宏
    -D_DEBUG       # 定义_DEBUG宏（Windows兼容）
    -fno-omit-frame-pointer  # 保留帧指针，便于调试
    -fno-inline    # 禁用内联优化，便于单步调试
)

# Release版本编译选项
set(RELEASE_COMPILE_OPTIONS
    -O3            # 最高优化级别
    -DNDEBUG       # 禁用断言（发布版本）
    -flto          # 链接时优化
)

# RelWithDebInfo版本编译选项（发布版本但包含调试信息）
set(RELWITHDEBINFO_COMPILE_OPTIONS
    -g             # 生成调试信息
    -O2            # 适度优化
    -DNDEBUG       # 禁用断言
)

# 根据构建类型设置编译选项
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "配置Debug构建模式")
    target_compile_options(SNN_Static PRIVATE ${DEBUG_COMPILE_OPTIONS})
    target_compile_options(SNN_Test PRIVATE ${DEBUG_COMPILE_OPTIONS})
elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
    message(STATUS "配置Release构建模式")
    target_compile_options(SNN_Static PRIVATE ${RELEASE_COMPILE_OPTIONS})
    target_compile_options(SNN_Test PRIVATE ${RELEASE_COMPILE_OPTIONS})
elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    message(STATUS "配置RelWithDebInfo构建模式")
    target_compile_options(SNN_Static PRIVATE ${RELWITHDEBINFO_COMPILE_OPTIONS})
    target_compile_options(SNN_Test PRIVATE ${RELWITHDEBINFO_COMPILE_OPTIONS})
else()
    message(WARNING "未知的构建类型: ${CMAKE_BUILD_TYPE}，使用Debug模式")
    target_compile_options(SNN_Static PRIVATE ${DEBUG_COMPILE_OPTIONS})
    target_compile_options(SNN_Test PRIVATE ${DEBUG_COMPILE_OPTIONS})
endif()

# 为Debug模式设置链接器选项
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    # 保留调试符号，不剥离
    set_target_properties(SNN_Static PROPERTIES
        LINK_FLAGS "-g"
    )
    set_target_properties(SNN_Test PROPERTIES
        LINK_FLAGS "-g"
    )
endif()

# 测试目标
# add_test(NAME CoreTests COMMAND SNN_Test)
