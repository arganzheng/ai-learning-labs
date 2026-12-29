// find.cpp：运行时打开 libadd.so，按名字找函数
#include <cstdio>
#include <dlfcn.h>
int main() {
  void* lib = dlopen("./libadd.so", RTLD_NOW);
  std::printf("add: %s\n", dlsym(lib, "add") ? "found" : "not found");
  std::printf("_Z3addii: %s\n", dlsym(lib, "_Z3addii") ? "found" : "not found");

  int (*fn)(int, int) = reinterpret_cast<int (*)(int, int)>(dlsym(lib, "_Z3addii"));
  std::printf("fn(1, 2) = %d\n", fn(1, 2));
}
