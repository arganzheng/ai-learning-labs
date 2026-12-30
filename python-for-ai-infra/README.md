# Python 在 AI-Infra：从语言机制到生产交付 — 配套代码

博客系列：[总纲](https://arganzheng.life/python-for-ai-infra.html)。这些脚本是写文章时用来验证每个结论的最小实验，只依赖标准库，`python3 xxx.py` 直接跑；输出就是文章里引用的行为。

## 语言机制与运行时内幕（01–06）

| 脚本 | 文章 | 内容 |
|---|---|---|
| `01-language-mechanisms/code_objects_and_scopes.py` | [01 代码如何被执行](https://arganzheng.life/python-execution-model-code-objects-functions-and-frames.html)、[02 作用域与闭包](https://arganzheng.life/python-scopes-and-closures.html) | `dis`、code object、函数对象、frame 与 traceback、LEGB、闭包晚绑定、`nonlocal`、`UnboundLocalError`、小整数缓存 |
| `01-language-mechanisms/import_system.py` | [03 模块与导入系统](https://arganzheng.life/python-modules-and-the-import-system.html) | `__spec__` / loader、内建与扩展模块、`sys.meta_path`、`path_hooks`、`find_spec`、`sys.modules` 身份 |
| `01-language-mechanisms/meta_path_finder.py` | [03 模块与导入系统](https://arganzheng.life/python-modules-and-the-import-system.html) | 自定义 `MetaPathFinder`：屏蔽一个模块、追踪 import 请求 |
| `01-language-mechanisms/object_model_and_descriptors.py` | [05 对象模型与协议](https://arganzheng.life/python-object-model-and-protocols.html) | `type` 与元类、数据 / 非数据描述符优先级、bound method、`__getattr__` vs `__getattribute__`、`__new__`、MRO、`__eq__` 使 `__hash__` 失效、`__slots__` |
| `01-language-mechanisms/generators_context_managers_exceptions.py` | [04 异常处理与失败传播](https://arganzheng.life/python-exceptions-and-failure-propagation.html)、[05 对象模型与协议](https://arganzheng.life/python-object-model-and-protocols.html)、[06 装饰器、生成器与上下文管理器](https://arganzheng.life/python-decorators-generators-and-context-managers.html) | property 里的 `AttributeError` 被 `__getattr__` 吞掉、`super()` 的 `__class__` cell、生成器状态与 `close()`、`with` 的展开、`contextmanager` 异常注入、异常链、`finally` |
| `01-language-mechanisms/decorators_and_callables.py` | [06 装饰器、生成器与上下文管理器](https://arganzheng.life/python-decorators-generators-and-context-managers.html) | 装饰 `classmethod` 的 `TypeError`、类装饰器丢失 `self`、用 `__get__` 修好 |

## 并发、异步与任务协作（10）

| 脚本 | 文章 | 内容 |
|---|---|---|
| `03-concurrency/thread_pool_semantics.py` | [10 线程与进程](https://arganzheng.life/python-concurrency-threads-and-processes.html) | `Future.cancel` 只对未开始的任务有效、`result(timeout)` 不停 worker、`shutdown(cancel_futures=True)`、`Event` 停止标志、`threading.local` vs `contextvars` 在 `asyncio.to_thread` 中的行为、有界 `queue.Queue` |
| `03-concurrency/process_pool_semantics.py` | [10 线程与进程](https://arganzheng.life/python-concurrency-threads-and-processes.html) | 进程池的 cancel 语义、`contextvars` 不跨进程、worker 被杀 → `BrokenProcessPool`、有界 `mp.Queue` |

字节码与 `dis` 输出随 CPython 版本变化（这里用 3.12 跑），其他行为在 3.10+ 上一致。
