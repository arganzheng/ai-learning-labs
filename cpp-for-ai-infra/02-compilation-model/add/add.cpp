// add.cpp
#include "add.h"
static int check(int x) { return x; }          // 只在本文件里用
int add(int a, int b) { return check(a) + check(b); }
