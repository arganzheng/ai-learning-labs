# C++ 在 AI-Infra：从对象模型到算子扩展 — 配套代码

博客系列：[总纲](https://arganzheng.life/cpp-for-ai-infra.html)。

目录前面的数字是文章的篇号，进目录跑 `./run.sh` 就会编译并运行。01、04–14 的输出与 `expected.txt` 比较，15–17 见下文。示例按 C++20 编译。

## 读 C++ 源码需要的语法

`01-syntax/`：`ex01`–`ex09`（`*_err.cpp` 故意编不过），每个文件 5～30 行，对应文中一个小节。

```bash
cd 01-syntax && ./run.sh      # 编译、运行，输出与 expected.txt 逐字比较
```

## 编译模型

`02-compilation-model/`，需要支持 C++20 的编译器。

| 目录 | 演示 |
|---|---|
| `add/` | 贯穿全文的三个文件：四个阶段、`nm`、动态库、rpath、`dlopen` |
| `device/` | 一个类怎样分写在 `.h` 和 `.cpp` 里 |
| `limit/` | 同一个 `inline` 函数两份定义不一样：只换链接顺序，结果就变 |
| `visibility/` | `-fvisibility=hidden` 下，哪些函数库外能用 |
| `archive/` | 静态库只取被引用的 `.o` |
| `pyinit/` | `PyMODINIT_FUNC` 自带导出标记（需要 `python3-config`） |
| `errors/` | 七种常见报错，每种一个最小的文件 |
| `libtorch/` | 手写命令链接 PyTorch（要先 `pip install torch==2.14.0`） |

```bash
cd 02-compilation-model && ./run.sh
cd 02-compilation-model/libtorch && ./run.sh
```

## 工程布局、对象与所有权、模板、多态、宏与静态注册、并发、工具链

| 目录 | 演示 |
|---|---|
| `03-project-layout/` | 命名空间的名字查找；三步搭出分层的 CMake 工程；`wheel.sh` 看 torch 的 wheel 里有哪些库 |
| `04-objects-and-ownership-1/` | 栈与堆、拷贝、临时对象、vector 扩容、double free、移动、按值返回、`noexcept` |
| `05-objects-and-ownership-2/` | RAII、析构顺序、`unique_ptr`、`shared_ptr` / `weak_ptr`、循环引用、二十行的引用计数 |
| `06-templates/` | 实例化、推导、枚举到类型的映射、lambda 捕获、手写与用宏的 dtype 分派、`ArrayRef` 的最小版、`requires`、`decltype` 与 `std::declval`、偏特化、用 `if` 选出编译好的一份、很长的模板报错 |
| `07-polymorphism-1/` | 虚函数与 vptr、漏写 `const`、虚析构、切片、函数指针、`std::function` 何时分配内存、最小的 `function_ref`、CRTP |
| `08-polymorphism-2/` | 签名不同的函数放进一个数组、注册时记下签名、`union` 加 tag、`std::variant`、从 Stack 取参数、按 key 集合分发 |
| `09-macros-1/` | `#` 与 `##`、`__COUNTER__`、X-macro、自己写 `CHECK`、异常怎样接、同一文件按指令集编两遍 |
| `10-macros-2/` | main 之前的自注册、把宏展开成函数头、`dlopen` 时注册、初始化顺序、`std::call_once` |
| `11-concurrency-1/` | 启动线程、忘记 `join`；丢失的加一、`mutex`、读写锁、线程池、`future`、`atomic`、`call_once`、缩小版的 watchdog；用 ThreadSanitizer 检查每种写法 |
| `12-concurrency-2/` | `thread_local`、守卫、没有名字的守卫、嵌套、按 key 集合分发、把 TLS 带到另一个线程；OpenMP；`no_grad_threads.py` 用真实的 torch 看 `no_grad` 影响谁 |
| `13-python-binding-1/` | 同一个模块用 Python C API 和 pybind11 各写一遍；引用计数逐步打印；自己写 `type_caster`；释放和重新获取 GIL。`torch/` 需要 torch 2.14.0：同一个 `Tensor` 在 C++ 和 Python 两边的计数 |
| `14-python-binding-2/` | ABI：加一个字段只重编一边；`std::string` 的两种布局和 `undefined symbol`（Linux）；`abi3`。`torch/`：同一个 `.so` 装到两个版本的 PyTorch 上，经典写法和 stable ABI 对照 |
| `15-toolchain-1/` | `find_package(Torch)`；编译选项逐个对照；增量构建与 ccache；编译数据库与 clangd；C++ 标准、libstdc++、glibc 对不上时的报错（要 Docker） |
| `16-toolchain-2/` | gdb / lldb 会话、`-O2` 下的变量、core dump 与 `addr2line`；四种未定义行为和四种 sanitizer；从 Python 断进 C++ kernel |
| `17-toolchain-3/` | gtest 的断言、fixture、参数化；clang-format 与 clang-tidy；故意改坏 mini-c10，看测试能不能发现 |

15–17 要在 Linux 上跑，依赖见 `.github/workflows/test.yml` 的 `cpp-toolchain`；输出留在各自的 `build/*.txt`，`expect.txt` 只检查关键的几行。

```bash
cd 06-templates && ./run.sh      # 编译、运行，输出与 expected.txt 比较
```

## mini-c10：贯穿系列的迷你 Tensor 运行时

[`mini-c10/`](mini-c10/)：一步一个完整的工程，从一个空库做到能从 Python 调用、有测试。见它自己的 README。
