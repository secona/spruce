#include "spruce/CUDA.h"
#include "spruce/TileTransfer.h"
#include "llvm/ADT/ScopeExit.h"

#include "Utils.h"

using namespace spruce;

void testSelectedTilesTransfer() {
  Tensor a("A", {17});

  auto data = a.getData();
  data.insert({1}, 3.0f);
  data.insert({16}, -2.0f);

  SparsityPropagation spa(Einsum("i->i", {a}), {a});
  auto values = spa.inputs[0].pack(a);

  DeviceTiles input(spa.inputs[0]), output(spa.output);
  input.upload(values);

  std::vector<__half> received(values.size());
  input.download(received);

  assert(received == values);
  assert(spa.output.getTiles().size() == 2);

  // Fill output tiles independently to check their address and download order.
  for (size_t i = 0; i < 2; ++i)
    CHECK_CUDA(cuMemcpyDtoD(output.getTilePointer(i),
                            input.getTilePointer(1 - i), 8 * sizeof(__half)));
  std::rotate(values.begin(), values.begin() + 8, values.end());
  output.download(received);
  assert(received == values);
}

void testEmptyTransfer() {
  Tensor zero("Z", {8});
  SparsityPropagation empty(Einsum("i->i", {zero}), {zero});
  DeviceTiles buffer(empty.output);
  buffer.upload({});
  buffer.download({});
}

int main() {
  const auto initResult = cuInit(0);
  if (initResult == CUDA_ERROR_NO_DEVICE)
    return 77;
  CHECK_CUDA(initResult);

  CUdevice device;
  CHECK_CUDA(cuDeviceGet(&device, 0));

  CUcontext context;
  CHECK_CUDA(cuDevicePrimaryCtxRetain(&context, device));

  llvm::scope_exit release([&] { cuDevicePrimaryCtxRelease(device); });
  CurrentContextGuard current(context);

  testSelectedTilesTransfer();
  testEmptyTransfer();
}
