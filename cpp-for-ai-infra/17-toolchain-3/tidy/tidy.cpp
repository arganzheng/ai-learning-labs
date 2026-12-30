#include <string>
#include <utility>
#include <vector>

struct Request {
  std::string prompt;
  std::vector<int> tokens;
};

// 按值传进来，又只读：每次调用拷贝一整个 Request
size_t length(Request r) { return r.tokens.size(); }

size_t total(const std::vector<Request>& batch) {
  size_t n = 0;
  for (auto r : batch) n += length(r);          // 每一轮拷贝一个 Request
  return n;
}

std::string submit(std::vector<Request>& queue, Request r) {
  queue.push_back(std::move(r));
  return r.prompt;                              // r 已经被移走了
}

int* find(std::vector<int>& v, int x) {
  for (int& e : v)
    if (e == x) return &e;
  return NULL;
}

int first(const int* p) {
  int buf[4];
  if (p != NULL) buf[0] = *p;
  return buf[0];                                // p 是空指针时，buf[0] 没有写过
}
