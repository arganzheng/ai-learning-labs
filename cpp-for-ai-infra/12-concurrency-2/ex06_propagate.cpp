#include <cstdio>
#include <functional>
#include <thread>
#include <utility>

thread_local bool grad = true;

struct Snapshot {                        // 构造时拍下当前线程的值
  bool grad_value = grad;
};
struct SnapshotGuard {                   // 装上快照，析构时恢复
  Snapshot prev;
  SnapshotGuard(const Snapshot& s) { grad = s.grad_value; }
  ~SnapshotGuard() { grad = prev.grad_value; }
};

std::function<void()> wrap(std::function<void()> f) {
  return [s = Snapshot(), f = std::move(f)] {   // 在调用方线程上拍
    SnapshotGuard guard(s);                     // 在工作线程上装
    f();
  };
}

int main() {
  grad = false;
  auto show = [](const char* name) { std::printf("%s: grad=%d\n", name, grad); };
  std::thread plain([&] { show("plain  "); });
  plain.join();
  std::thread wrapped(wrap([&] { show("wrapped"); }));
  wrapped.join();
}
