#include <string>
#include <utility>

bool moved_from_is_empty() {
  std::string a = "text that is too long for the small buffer";
  std::string b = std::move(a);
  // NOLINTNEXTLINE(bugprone-use-after-move)
  return a.empty();
}
