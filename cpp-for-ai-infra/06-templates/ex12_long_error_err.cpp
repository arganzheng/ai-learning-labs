#include <algorithm>
#include <list>

int main() {
  std::list<int> v{3, 1, 2};
  std::sort(v.begin(), v.end());   // std::sort needs random-access iterators
}
