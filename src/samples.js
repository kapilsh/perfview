// Example traces in public/samples, recorded on a real GPU by scripts/make_traces.py.
// The prose is written by hand; the numbers on each card are measured off the files
// by scripts/sample_stats.mjs into samples.stats.json, and a test keeps them current.

import stats from './samples.stats.json' with { type: 'json' }

export const GROUPS = [
  ['problems', 'What to look for'],
  ['runs', 'How PyTorch runs it'],
  ['formats', 'Recorders and options'],
]

export const SAMPLES = [
  {
    id: 'training', group: 'problems', title: 'A healthy training step', files: ['kineto.json.gz'],
    blurb: 'Three steps of a small GPT with stacks, shapes and memory. The GPU is never short of work: start here.',
  },
  {
    id: 'starved', group: 'problems', title: 'A starved GPU', files: ['starved.json.gz'],
    blurb: 'The same model behind a slow input pipeline. The summary names the line of Python the GPU is waiting for.',
  },
  {
    id: 'sync', group: 'problems', title: 'A sync in the loop', files: ['sync.json.gz'],
    blurb: 'Logging each parameter’s norm with .item() stops the CPU until the GPU catches up: 51 times a step, once per parameter.',
  },
  {
    id: 'overlap', group: 'problems', title: 'Copies hidden behind compute', files: ['overlap.pftrace.gz'],
    blurb: 'The next batch is copied in on a second stream while the first computes on this one, so the copy costs no time.',
  },
  {
    id: 'megakernel', group: 'problems', title: 'A megakernel', files: ['megakernel.pftrace.gz'],
    blurb: 'A 16-layer MLP as eager PyTorch launches it, 32 kernels with gaps between, then all of it in one Triton kernel.',
  },
  {
    id: 'compiled', group: 'runs', title: 'torch.compile', files: ['compiled.json.gz'],
    blurb: 'The training step compiled: Inductor’s fused Triton kernels in place of most of the ATen ones.',
  },
  {
    id: 'graphs', group: 'runs', title: 'CUDA graphs', files: ['graphs.pftrace.gz'],
    blurb: 'Recorded with cuspy. One call on the CPU starts a whole forward or backward pass; select it to see them all.',
  },
  {
    id: 'ddp', group: 'runs', title: 'Two DDP ranks', files: ['ddp-rank0.json.gz', 'ddp-rank1.json.gz'],
    blurb: 'Each rank in its own view. Compare them in the kernel and operator tables.',
  },
  {
    id: 'cuspy', group: 'formats', title: 'cuspy .pftrace', files: ['cuspy.pftrace.gz'],
    blurb: 'Recorded by PyTorch’s new CUPTI backend and saved in Perfetto’s own format, with GPU power and clocks.',
  },
  {
    id: 'features', group: 'formats', title: 'Every profiler option', files: ['features.json.gz'],
    blurb: 'Sync events, memory, NCCL, torch.compile, a CUDA graph, a second stream and an allocation that fails.',
  },
].map((s) => ({ ...s, stats: stats[s.id] }))

export const sampleById = (id) => SAMPLES.find((s) => s.id === id)
