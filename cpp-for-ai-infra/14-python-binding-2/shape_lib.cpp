#include "shape.h"

static const Shape shape = {
    6,       // numel
#ifdef V2
    7,       // version
#endif
    2,       // ndim
};
const Shape* make_shape() { return &shape; }
int64_t shape_ndim(const Shape* s) { return s->ndim; }
