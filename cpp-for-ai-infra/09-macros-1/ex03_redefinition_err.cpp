struct Reg { Reg(const char*) {} };
#define REGISTER(name) static const Reg r(name);
REGISTER("add")
REGISTER("mul")
int main() {}
