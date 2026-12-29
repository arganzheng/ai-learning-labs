struct Tensor {
  void* p;
  template <typename T> T* data_ptr() const { return static_cast<T*>(p); }
};

int main() {
  float buf[2] = {1, 2};
  Tensor x{buf};
  float* p = x.data_ptr();
}
