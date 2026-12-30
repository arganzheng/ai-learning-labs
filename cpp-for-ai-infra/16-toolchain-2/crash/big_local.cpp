#include <pthread.h>
#include <cstdio>
#include <thread>

float kernel(int mb) {
  volatile float buf[1 << 20];   // 4 MB
  buf[0] = static_cast<float>(mb);
  buf[(1 << 20) - 1] = 1;
  return buf[0];
}

int main() {
  std::printf("main thread: %g\n", kernel(4));
  std::fflush(stdout);
  std::thread([] {
#ifdef __APPLE__
    size_t size = pthread_get_stacksize_np(pthread_self());
#else
    pthread_attr_t a; size_t size = 0;
    pthread_getattr_np(pthread_self(), &a);
    pthread_attr_getstacksize(&a, &size);
#endif
    std::printf("worker stack: %zu KB\n", size / 1024);
    std::fflush(stdout);
    std::printf("worker thread: %g\n", kernel(4));
  }).join();
}
