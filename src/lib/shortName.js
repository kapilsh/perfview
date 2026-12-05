// Names short enough to read in a box on a timeline.
//
// A GPU kernel's name is its whole C++ signature, and the first hundred
// characters of most are the same. What tells them apart is the functor buried
// in the template arguments, so that goes first:
//   void at::native::vectorized_elementwise_kernel<4, at::native::GeluCUDAKernelImpl(...
//     -> Gelu · vectorized_elementwise_kernel

// Templates that say how a kernel loops, not what it computes.
const GENERIC = /^(vectorized_elementwise_kernel|elementwise_kernel|elementwise_kernel_with_index|multi_tensor_apply_kernel|reduce_kernel|Kernel2?|global_kernel)$/
const SHAPES = /^(Unary|Binary|Ternary|Pointwise)(Op)?(Scalar|Tensor|List)*$/

function functor(args) {
  const gemm = /cutlass_\w*?([sdhcz]?gemm\w*)/.exec(args)
  if (gemm) { return gemm[1] }
  const seen = args.matchAll(/(\w+?)(?:CUDAKernelImpl|KernelImpl|_kernel_cuda|_kernel_impl|Functor|_functor)(?:_(\w+))?(?=[<(,>: ])|std::(multiplies|divides|plus|minus)\b|::(Sqrt|Exp|Abs|Neg|Reciprocal)</g)
  for (const [, a, b, op, fn] of seen) {
    const s = op ?? fn ?? (a === 'CUDA' && b ? b : a)
    if (!SHAPES.test(s) && !/^(gpu|func_wrapper)/.test(s)) { return s }
  }
  return null
}

/**
 * The function's own name: what comes before its parameter list, less any
 * return type. Both can be full of template arguments, so brackets are counted.
 */
function kernelName(s) {
  const flat = s.replaceAll('(anonymous namespace)::', '')
  let depth = 0, word = 0, cut = -1, open = -1, args = ''
  for (let i = 0; i < flat.length; i++) {
    const c = flat[i]
    if (c === '<') {
      if (depth++ === 0) { open = i }
    } else if (c === '>') {
      if (--depth === 0) { args = flat.slice(open, i + 1); cut = open }
    } else if (depth === 0 && c === '(') {
      if (cut < word) { cut = i }
      break
    } else if (depth === 0 && c === ' ') {
      word = i + 1
      cut = -1
      args = ''
    } else if (depth === 0 && c === ':') { cut = -1; args = '' }
  }
  const path = flat.slice(word, cut < word ? undefined : cut).replace(/<.*>/, '').split('::')
  // cuBLAS has a "kernel" in every namespace: gemvx::kernel, dot::kernel.
  const base = path.slice(path.at(-1) === 'kernel' ? -2 : -1).join('::')
  const what = GENERIC.test(base) ? functor(args) : null
  return what ? `${what} · ${base}` : base || s
}

export function shortName(s) {
  if (s.startsWith('nn.Module: ')) { return s.slice(11) }
  const builtin = /^<built-in (?:function|method) (\w+)/.exec(s)
  if (builtin) { return `${builtin[1]} (built-in)` }
  if (s.startsWith('autograd::engine::evaluate_function: ')) { return `${s.slice(37)} (backward)` }
  // torch/nn/modules/linear.py(134): forward
  const py = /^(.*?)([^/\\]+\.py)\((\d+)\): (.*)$/.exec(s)
  if (py) { return `${py[4]}  ${py[2]}:${py[3]}` }
  // A C++ signature ends in its argument list. "Memcpy HtoD (Pageable ->
  // Device)" has a space before the bracket and is already readable.
  if (/[\w>]\(.*\)$/.test(s) && (s.includes('::') || s.startsWith('void '))) { return kernelName(s) }
  return s
}
