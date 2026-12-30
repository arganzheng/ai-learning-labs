#include <cstdio>

struct Config { int rows; int cols; };

int numel(const Config* c) {
  return c->rows * c->cols;
}

void report(const Config* c) {
  std::printf("numel = %d\n", numel(c));
}

int main(int argc, char**) {
  Config ok{2, 3};
  report(&ok);
  report(argc > 1 ? &ok : nullptr);
}
