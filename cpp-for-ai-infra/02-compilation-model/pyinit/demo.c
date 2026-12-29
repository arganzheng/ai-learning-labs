// demo.c：用 -fvisibility=hidden 编译，看哪个函数被导出
#include <Python.h>
int other(void) { return 0; }

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "demo", NULL, -1, NULL, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit_demo(void) { return PyModule_Create(&module); }
