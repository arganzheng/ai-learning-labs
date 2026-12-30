// main.cpp：一个只用 PyTorch C++ 接口的程序
#include <torch/torch.h>
#include <iostream>

int main() {
  at::Tensor a = torch::ones({2, 3});
  std::cout << (a * 2).sum().item<float>() << "\n";
}
