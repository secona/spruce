// RUN: spruce-opt -spruce-pipeline -verify-roundtrip %s | FileCheck %s

// CHECK-LABEL: llvm.func @spgemm

#A_sp = #spruce.sparsity<[
  #spruce.dim_mask<64, [1]>,
  #spruce.dim_mask<64, [-1]>
]>

#B_sp = #spruce.sparsity<[
  #spruce.dim_mask<64, [-1]>,
  #spruce.dim_mask<64, [1]>
]>

#out_sp = #spruce.sparsity<[
  #spruce.dim_mask<64, [1]>,
  #spruce.dim_mask<64, [1]>
]>

func.func @spgemm(
  %A: tensor<64x64xf16, #A_sp>,
  %B: tensor<64x64xf16, #B_sp>
) -> tensor<64x64xf16, #out_sp> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<64x64xf16, #out_sp>
  %C = linalg.fill
    ins(%zero : f16)
    outs(%empty : tensor<64x64xf16, #out_sp>) -> tensor<64x64xf16, #out_sp>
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
  } ins(%A, %B: tensor<64x64xf16, #A_sp>, tensor<64x64xf16, #B_sp>)
    outs(%C: tensor<64x64xf16, #out_sp>) {
    ^bb0(%a: f16, %b: f16, %c: f16):
      %product = arith.mulf %a, %b : f16
      %sum = arith.addf %c, %product : f16
      linalg.yield %sum : f16
  } -> tensor<64x64xf16, #out_sp>
  return %result : tensor<64x64xf16, #out_sp>
}
