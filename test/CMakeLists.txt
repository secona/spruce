add_executable(TestEinsum TestEinsum.cpp)
target_link_libraries(TestEinsum PRIVATE Spruce)
add_test(NAME TestEinsum COMMAND TestEinsum)
