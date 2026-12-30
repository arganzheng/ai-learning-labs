#include <vector>
#include "c10/core/Device.h"
#include <c10/util/ArrayRef.h>
template<typename T> T* find(std::vector<T> &v,const T &x){
    for(auto& e:v){ if(e==x) return &e; }
    return nullptr;
}
class Pool { public: Pool(int n): size_(n) {}
  void allocate_with_alignment(int bytes, int alignment, bool zero_fill, const char *name);
  private: int size_; };
