// minic10/core/DispatchKey.h：对照 c10/core/DispatchKey.h
#pragma once

namespace minic10 {

// 值的大小就是优先级：参数里有 CPU 也有 Meta 时，取大的那个
enum class DispatchKey { CPU, Meta, NumKeys };

inline const char* toString(DispatchKey k) { return k == DispatchKey::CPU ? "CPU" : "Meta"; }

}  // namespace minic10
