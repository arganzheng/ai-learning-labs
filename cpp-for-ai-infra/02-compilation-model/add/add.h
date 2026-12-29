// add.h
#pragma once
int add(int a, int b);                         // 声明：没有函数体
inline int twice(int x) { return add(x, x); }  // 头文件里带函数体，要写 inline
