#include <cstdio>
#include <dlfcn.h>
int main(int, char** argv) {
  std::printf("main start\n");
  void* handle = dlopen(argv[1], RTLD_NOW);
  std::printf("dlopen returned %s\n", handle ? "ok" : dlerror());
}
