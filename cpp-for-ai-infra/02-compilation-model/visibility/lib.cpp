// lib.cpp
#include "lib.h"
static int helper() { return 1; }
int exported() { return helper() + unmarked(); }
int unmarked() { return 2; }
