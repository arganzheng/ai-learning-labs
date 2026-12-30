#include <stdexcept>
#define CHECK(cond) if (!(cond)) { throw std::runtime_error(#cond); }
void f(bool debug, int x) {
  if (debug) CHECK(x > 0);
  else x = 1;
}
int main() {}
