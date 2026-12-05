#include <string_view>
#undef NDEBUG
#include <cassert>

template <typename Exception, typename Func>
void assertThrows(std::string_view message, Func &&func) {
  try {
    func();
    assert(false && "Expected an exception");
  } catch (const Exception &e) {
    assert(std::string_view(e.what()) == message);
  }
}
