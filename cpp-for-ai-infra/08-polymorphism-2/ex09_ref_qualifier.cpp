#include <cstdio>
#include <string>
#include <utility>

struct Box {
  std::string s;
  std::string& get() &  { return s; }
  std::string  get() && { return std::move(s); }
};

int main() {
  Box box{"a string that lives on the heap"};
  const std::string& r = box.get();                // 借
  std::string copy = box.get();
  std::printf("borrowed is box.s: %d, copy has %zu chars\n", &r == &box.s, copy.size());
  std::string moved = std::move(box).get();
  std::printf("moved has %zu chars, box has %zu\n", moved.size(), box.s.size());
}
