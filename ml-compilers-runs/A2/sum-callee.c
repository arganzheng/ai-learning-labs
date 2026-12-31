static int scale(int n, int factor) {
  return n * factor;
}

int sum_with_callee(int *a, int n, int factor) {
  int s = 0;
  for (int i = 0; i < n; i++)
    s += a[i] * scale(n, factor);
  return s;
}
