# mini-c10：贯穿 C++ 系列的迷你 Tensor 运行时

按 PyTorch 的 `c10` 与 Dispatcher 缩写。一个目录是一步，目录前面的数字是博客系列里的篇号；每一步都是完整的工程，能单独编译，相邻两步可以直接比较：

```bash
diff -ru 05-first-tensor 06-kernel-by-dtype
```

| 目录 | 新增 | 跑出什么 |
|---|---|---|
| `03-first-library` | `Version`、最小的 `CMakeLists.txt` | 程序链接上 `libminic10` |
| `05-first-tensor` | `intrusive_ptr`、`Allocator`、`StorageImpl`、`TensorImpl`、`Tensor` | 引用计数逐行变化，内存在哪一行归还 |
| `06-kernel-by-dtype` | `ArrayRef`、类型映射、`MINI_DISPATCH_FLOATING_TYPES`、`add`、`mul` | 同一个 `add`，float 和 double 各跑一份代码 |
| `08-dispatcher` | `DispatchKey`、`KernelFunction`、`IValue`、`Dispatcher` | 同一行 `add(a, b)` 按参数跑到 CPU 或 Meta kernel |
| `09-mini-check` | `MINI_CHECK`、`Error`；`ScalarType` 改由一张表展开 | 报错带条件原文、文件和行号 |
| `10-self-register` | `MINI_LIBRARY`、`MINI_LIBRARY_IMPL`、`MINI_API` | `main` 之前算子已经注册好；四种链接方式的对照 |
| `11-atomic-refcount` | 引用计数改成 `std::atomic` | 8 个线程拷贝同一个 Tensor，计数不丢 |
| `12-grad-mode-and-parallel` | `GradMode`、`NoGradGuard`、`parallel_for` | 守卫只影响自己的线程；循环切成几块 |
| `13-python-module` | `_minic10` 模块（pybind11） | 从 Python 调 `add` |
| `15-full-cmake` | 完整的 `CMakeLists.txt` | 构建类型、开关、`compile_commands.json` |
| `16-sanitizer` | `USE_ASAN` | 找到一次 use-after-free |
| `17-tests` | gtest 测试、`.clang-format` | 两组测试 |

## 运行

需要支持 C++20 的编译器和 CMake ≥ 3.18；13 起需要 Python 和 pybind11。没有 CMake 时可以 `pip install cmake pybind11`。

```bash
./run.sh          # 逐步编译、运行，输出与 expected.txt 逐字比较
./run.sh 05       # 只跑一步
```

也可以进到某一步自己编译：

```bash
cd 05-first-tensor
cmake -S . -B build
cmake --build build
./build/demo
```

在 Linux（g++）和 macOS（Apple clang）上验证过，不需要 GPU。
