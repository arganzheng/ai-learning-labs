#include <vector>

void append(std::vector<int>& v) { v.push_back(1); }

int main() {
  append(std::vector<int>{});
}
