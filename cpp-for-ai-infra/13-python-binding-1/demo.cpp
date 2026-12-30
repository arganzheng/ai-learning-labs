// 只用 Python C API 写的模块
#include <Python.h>

int add(int a, int b) { return a + b; }

static PyObject* py_add(PyObject* self, PyObject* args) {
  int a, b;
  if (!PyArg_ParseTuple(args, "ii", &a, &b)) return nullptr;   // 失败：Python 异常已经设好
  return PyLong_FromLong(add(a, b));                           // 把结果装成 Python 的 int
}

static PyMethodDef methods[] = {
    {"add", py_add, METH_VARARGS, "add two ints"},
    {nullptr, nullptr, 0, nullptr},                            // 结尾标记
};

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "demo", nullptr, -1, methods};

PyMODINIT_FUNC PyInit_demo() { return PyModule_Create(&module); }
