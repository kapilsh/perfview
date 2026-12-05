import assert from 'node:assert/strict'
import { test } from 'node:test'

import { shortName } from '../src/lib/shortName.js'

const A = 'at::native::(anonymous namespace)::'
for (const [full, want] of [
  ['void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(at::TensorIteratorBase&, at::native::GeluType)::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul>, false>(int, char*)', 'Gelu · vectorized_elementwise_kernel'],
  [`void ${A}multi_tensor_apply_kernel<${A}TensorListMetadata<2>, ${A}UnaryOpFunctor<float, 2, 1, 1>, at::native::Sqrt<float> >(${A}TensorListMetadata<2>)`, 'Sqrt · multi_tensor_apply_kernel'],
  ['void cutlass::Kernel2<cutlass_80_simt_sgemm_64x128_8x5_nt_align1>(cutlass_80_simt_sgemm_64x128_8x5_nt_align1::Params)', 'sgemm_64x128_8x5_nt_align1 · Kernel2'],
  ['std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float>(cublasGemvParamsEx<int, float>)', 'gemvx::kernel'],
  [`void ${A}cunn_SoftMaxForwardReg<float, long, 8>(float*, float const*)`, 'cunn_SoftMaxForwardReg'],
  ['ampere_sgemm_128x64_tn', 'ampere_sgemm_128x64_tn'],
  ['Memcpy HtoD (Pageable -> Device)', 'Memcpy HtoD (Pageable -> Device)'],
  ['torch/nn/modules/linear.py(134): forward', 'forward  linear.py:134'],
  ['nn.Module: Linear_3', 'Linear_3'],
  ['autograd::engine::evaluate_function: AddmmBackward0', 'AddmmBackward0 (backward)'],
  ['aten::linear', 'aten::linear'],
]) {
  test(want, () => assert.equal(shortName(full), want))
}
