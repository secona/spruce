// RUN: spruce-opt -spruce-pipeline -verify-roundtrip %s | FileCheck %s

// CHECK-LABEL: llvm.func @spgemm

#active = #spruce.dim_mask<64, [1]>
#full = #spruce.dim_mask<64, [-1]>
!lhs = tensor<64x64xf16, #spruce.sparsity<[#active, #full]>>
!rhs = tensor<64x64xf16, #spruce.sparsity<[#full, #active]>>
!out = tensor<64x64xf16, #spruce.sparsity<[#active, #active]>>

func.func @spgemm(
  %A: !lhs,
  %B: !rhs
) -> !out {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : !out
  %C = linalg.fill ins(%zero : f16) outs(%empty : !out) -> !out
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
  } ins(%A, %B: !lhs, !rhs)
    outs(%C: !out) {
    ^bb0(%a: f16, %b: f16, %c: f16):
      %product = arith.mulf %a, %b : f16
      %sum = arith.addf %c, %product : f16
      linalg.yield %sum : f16
  } -> !out
  return %result : !out
}
