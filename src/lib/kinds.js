// What an event is, and which stack of its thread it is drawn in.
//
// Kineto and cuspy both put everything a thread did -- Python frames,
// nn.Modules, ops, CUDA calls -- into one pile that nests sixty deep. Here
// each sort of thing gets its own group, so one can be read without the rest.

export const K = {
  op: 0, annotation: 1, python: 2, module: 3, runtime: 4, driver: 5,
  kernel: 6, memcpy: 7, memset: 8, gpuAnnotation: 9, sync: 10, overhead: 11, other: 12, graphNode: 13, memory: 14,
}
export const KIND_LABEL = [
  'CPU op', 'annotation', 'Python function', 'nn.Module', 'runtime call', 'driver call',
  'GPU kernel', 'memory copy', 'memset', 'GPU annotation', 'GPU sync', 'profiler overhead', 'other', 'graph node', 'memory event',
]

export const G = { annotation: 0, module: 1, python: 2, op: 3, gpuAnnotation: 4, gpu: 5, sync: 6, overhead: 7, memory: 8 }
export const N_GROUPS = 9
export const GROUP_OF = [
  G.op, G.annotation, G.python, G.module, G.op, G.op,
  G.gpu, G.gpu, G.gpu, G.gpuAnnotation, G.sync, G.overhead, G.op, G.gpu, G.memory,
]

const CATS = {
  cpu_op: K.op, user_annotation: K.annotation, python_function: K.python,
  kernel: K.kernel, gpu_memcpy: K.memcpy, gpu_memset: K.memset, gpu_user_annotation: K.gpuAnnotation,
  cuda_sync: K.sync, overhead: K.overhead, graph_event_node: K.graphNode, graph_host_node: K.graphNode,
  cpu_instant_event: K.memory,
}

export function kindOf(cat) {
  if (cat in CATS) { return CATS[cat] }
  // cuda_runtime, xpu_runtime, privateuse1_runtime, ...
  if (cat.endsWith('_runtime')) { return K.runtime }
  if (cat.endsWith('_driver')) { return K.driver }
  return K.other
}

export const isGpuWork = (k) => k === K.kernel || k === K.memcpy || k === K.memset
export const isLaunch = (k) => k === K.runtime || k === K.driver

/** Calls that make the CPU stand still until the GPU catches up. */
export const isWaitName = (name) => /^(cuda|hip)(Stream|Device|Event)Synchronize|^cu(Stream|Ctx|Event)Synchronize/.test(name)
/** Work that moves data between ranks. */
export const isCommName = (name) => /^(nccl|gloo|mpi|ucc|xccl|c10d)[:_]|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|broadcast_oop/i.test(name)
