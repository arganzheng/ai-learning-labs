#include "registry.h"
struct Reg { Reg() { ++num_ops; ++num_ops_fn(); } };
static const Reg r1, r2;
