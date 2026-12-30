// 每一步之后，这个对象的引用计数是多少
#include <Python.h>
#include <cstdio>

static void show(const char* step, PyObject* p) {
  std::printf("%-34s refcount = %zd\n", step, Py_REFCNT(p));
}

static PyObject* walk(PyObject*, PyObject*) {
  PyObject* list = PyList_New(1);
  PyObject* obj = PyLong_FromLong(123456789);
  show("PyLong_FromLong: new", obj);
  PyList_SET_ITEM(list, 0, obj);
  show("PyList_SET_ITEM: stolen by list", obj);
  PyObject* item = PyList_GetItem(list, 0);
  show("PyList_GetItem: borrowed", item);
  Py_INCREF(item);
  show("Py_INCREF: now item owns one", item);
  Py_DECREF(list);
  show("Py_DECREF(list): list is gone", item);
  Py_DECREF(item);                       // 1 -> 0，对象被释放
  std::fflush(stdout);
  Py_RETURN_NONE;
}

// 多加了一次：调用方用完放手之后，计数也回不到 0
static PyObject* leaky(PyObject*, PyObject*) {
  PyObject* obj = PyList_New(0);
  Py_INCREF(obj);
  return obj;
}
static PyObject* fine(PyObject*, PyObject*) { return PyList_New(0); }

static PyMethodDef methods[] = {{"walk", walk, METH_NOARGS, nullptr},
                                {"leaky", leaky, METH_NOARGS, nullptr},
                                {"fine", fine, METH_NOARGS, nullptr},
                                {nullptr, nullptr, 0, nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "refs", nullptr, -1, methods};
PyMODINIT_FUNC PyInit_refs() { return PyModule_Create(&module); }
