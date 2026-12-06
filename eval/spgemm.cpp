#include "spruce/Spruce.h"
#include <iostream>

int main() {
  spruce::init();
  std::cout << "initialized\n";

  spruce::Tensor A("A");
  A.read("./data/G11-real.mtx");

  spruce::Tensor B("B");
  B.read("./data/G11-real.mtx");

  spruce::Kernel kernel("ij,jk->ik", {A, B});

  spruce::Timing t = kernel.compile();
  t.print();

  auto bytes = kernel.getDeviceMemory();
  std::cout << "device bytes input=" << bytes.inputBytes
            << " output=" << bytes.outputBytes
            << " schedule=" << bytes.metadataBytes << '\n';

  spruce::Timing::Aggregator aggregator;
  aggregator.iterate(50, [&kernel] { return kernel.run(); });
  aggregator.print();

  // for (int64_t row = 0; row < c.sizes[0]; ++row) {
  //   for (int64_t col = 0; col < c.sizes[1]; ++col) {
  //     auto index = c.offset + row * c.strides[0] + col * c.strides[1];
  //     std::cout << (col ? " " : "") << static_cast<float>(c.data[index]);
  //   }
  //   std::cout << '\n';
  // }
}
