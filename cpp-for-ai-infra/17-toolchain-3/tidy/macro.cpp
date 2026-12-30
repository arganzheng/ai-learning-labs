C10_DEFINE_bool(use_cache, true, "enable the cache")
int x = 1;
void f() { STEP(1) STEP(2) x = 2; }
