#include <cstdio>

struct Node { Node* next; };

int depth(const Node* n) {
  if (!n) return 0;
  return 1 + depth(n->next);
}

int main() {
  Node a{nullptr};
  a.next = &a;                 // 指向自己，永远走不到头
  std::printf("%d\n", depth(&a));
}
