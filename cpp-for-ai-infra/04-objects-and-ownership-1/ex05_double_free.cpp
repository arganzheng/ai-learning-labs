#include <cstdio>

struct Buffer {
  int* p;
  Buffer(int n) : p(new int[n]) { std::printf("new    %p\n", (void*)p); }
  ~Buffer()                     { std::printf("delete %p\n", (void*)p); std::fflush(stdout); delete[] p; }
};

int main() {
  Buffer a(4);
  Buffer b = a;
  std::printf("a.p=%p b.p=%p\n", (void*)a.p, (void*)b.p);
}
