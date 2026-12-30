int main() {
  int n = 10;
  int (*p)(int) = [n](int x) { return x + n; };
}
