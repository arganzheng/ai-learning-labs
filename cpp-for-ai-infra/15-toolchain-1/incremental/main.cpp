#include <cstdio>
int add_count(int, int);
const char* version();
int main() { std::printf("%s %d\n", version(), add_count(2, 3)); }
