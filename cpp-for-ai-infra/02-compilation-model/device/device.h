// device.h
#pragma once
struct Device {
  int type;
  int index;
  bool is_cuda() { return type == 1; }   // 类里直接写函数体
  int slot();                            // 只有声明
};
