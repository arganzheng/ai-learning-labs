#include <cstdio>
#include <string>

class Buffer {
 public:
  Buffer(std::string name, int size) : name_(name), size_(size) {
    std::printf("make %s, %d bytes\n", name_.c_str(), size_);
  }
  ~Buffer() { std::printf("free %s\n", name_.c_str()); }

  int size() const { return size_; }

 private:
  std::string name_;
  int size_;
};

int main() {
  Buffer a("a", 16);
  {
    Buffer b("b", 32);
    std::printf("inner: %d\n", a.size() + b.size());
  }
  std::printf("end of main\n");
}
