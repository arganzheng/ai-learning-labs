#include <cstdio>
#include "registry.h"
int main() { std::printf("global: %d ops, function static: %d ops\n", num_ops, num_ops_fn()); }
