struct Kernel {
  template <class R, class... A>
  virtual R call(A... args) = 0;
};
int main() {}
