// RUN: spruce-opt -split-input-file -convert-linalg-to-spruce -canonicalize -cse %s | FileCheck %s

#out_sp = #spruce.sparsity<[
  #spruce.dim_mask<16, [-1]>,
  #spruce.dim_mask<16, [-1]>
]>

// CHECK-LABEL: func.func @spgemm(
// CHECK: scf.for
// CHECK: spruce.kernel
// CHECK: spruce.mma
// CHECK: scf.for
// CHECK: spruce.kernel
// CHECK: spruce.mma
// CHECK: return

func.func @spgemm(
  %A: tensor<16x16xf16>,
  %B: tensor<16x16xf16>
) -> tensor<16x16xf16, #out_sp> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %C = tensor.empty() : tensor<16x16xf16, #out_sp>
  %result = linalg.generic {
    indexing_maps = [
      affine_map<(i,k,j) -> (i,j)>,
      affine_map<(i,k,j) -> (j,k)>,
      affine_map<(i,k,j) -> (i,k)>
    ],
    iterator_types = [
      "parallel",
      "parallel",
      "reduction"
    ]
  } ins(%A, %B: tensor<16x16xf16>, tensor<16x16xf16>)
    outs(%C: tensor<16x16xf16, #out_sp>) {
    ^bb0(%a: f16, %b: f16, %c: f16):
      %product = arith.mulf %a, %b : f16
      %sum = arith.addf %c, %product : f16
      linalg.yield %sum : f16
  } -> tensor<16x16xf16, #out_sp>
  return %result : tensor<16x16xf16, #out_sp>
}
