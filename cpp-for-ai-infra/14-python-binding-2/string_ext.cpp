// 扩展：调用库里的 check
#include <Python.h>
#include <string>

void check(bool ok, const std::string& msg);     // 平时来自库的头文件

static PyObject* run(PyObject*, PyObject*) {
  check(true, "hello");
  Py_RETURN_NONE;
}
static PyMethodDef methods[] = {{"run", run, METH_NOARGS, nullptr}, {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "string_ext", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_string_ext() { return PyModule_Create(&module); }
