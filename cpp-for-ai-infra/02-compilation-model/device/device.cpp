// device.cpp
#include "device.h"
static int base() { return 100; }        // 头文件里没有它
int Device::slot() { return base() + index; }
