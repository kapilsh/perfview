# perfview

A timeline for PyTorch profiler traces, in the browser. It does one job that
people open Perfetto for, with only the parts PyTorch needs.

- Reads Kineto's Chrome JSON and cuspy's `.pftrace`, plain, gzipped or zstd.
- Opens several traces, each in its own view that keeps its place when you switch.
- Click a kernel for the op, module and Python that launched it; click an op for
  the GPU work it started.
- History: every event in order, beside the timeline. Each follows the other.
- Summary of GPU busy time, the longest gaps and what the main thread was doing in them.
- Kernel and operator tables (and CUDA calls, ranges, modules, Python), for a whole trace, a selected stretch of it, or
  against another trace.

Files are read in the browser and never uploaded.

Ten example traces, recorded on a real GPU by `scripts/make_traces.py`, are under Examples: a healthy
training step, a starved GPU, a sync in the loop, copies hidden behind compute, a megakernel,
torch.compile, CUDA graphs, two DDP ranks, a cuspy `.pftrace`, and one with every profiler option on.

## Is it right?

Check any trace of yours against Perfetto's engine, which reads the file with its own code:

```
uv run scripts/verify.py my_trace.json.gz
```

It compares every event's name, thread, start and length to the nanosecond, how ops nest,
and how long the GPU was busy. `npm test` checks the rest against answers that are not ours:

| What | Against |
|---|---|
| Operator and kernel tables: calls, total, self, GPU time, memory | PyTorch's `key_averages()` of the same capture |
| Links from GPU work to its launch, and from forward to backward | the links the profiler wrote in the file |
| What a wait on a CUDA event waited for | the call the profiler names, and that the work ended before the wait did |
| `.pftrace` reading | the JSON export of the same capture |
| Nothing left out | a count of every record in the file (also at the foot of Summary) |

Known differences, all on purpose:

- Work under an op that calls itself is charged to it once. PyTorch charges it once per level.
- Python an op runs inside itself (PyTorch's native ops route through `torch/_native`) is the op's
  own time here. With `with_stack`, PyTorch takes it out of the op's self time.
- Profiler overhead (a CUPTI buffer request) is shown on its own row, and the op it interrupted
  keeps the time. Kineto writes it with no thread; PyTorch takes it out of that op's self time.
- GPU work launched with no op around it, such as a CUDA graph replay or a CuTeDSL kernel, counts
  toward the range it was launched in. Kineto gives such a launch no External id, so PyTorch
  leaves it out of the range's GPU time.
- A range gets the memory of its own thread. PyTorch gives it every thread's.
- CUDA calls cuspy records under an unknown thread are shown on the thread whose ops made them.
- Old traces are in whole microseconds. Two ops that round to no length at the same instant are drawn side by side; Perfetto nests them. The file does not say.
- Perfetto misreads the length of some CPU events in cuspy's `.pftrace`. The JSON of the same capture agrees with this viewer.
- cuspy in the 2026-10-30 nightly cuts short, in the `.pftrace` only, GPU work that overlaps the
  next on its stream (programmatic dependent launch). The 2026-12-04 nightly does not.
- Kineto writes the Python frames of threads it could not name with thread id 0. They are shown as thread 0; Perfetto puts them on the main thread, and where they overlap its frames, moves some of its ops to a second track, out of what they are nested in.

## Is it fast?

Opening a trace and zooming in on it, here and in Perfetto's UI, in the same Chrome on a 32-core machine:

| Trace | | Opens in | Peak memory | Zooming |
|---|---|---|---|---|
| 2.7 GB JSON, 8.8 million events | perfview | 3.7 s | 1.2 GB | 60 fps |
| | Perfetto | 24.8 s | 7.0 GB | 33 fps |
| the same, gzipped (247 MB) | perfview | 6.6 s | 3.8 GB | 60 fps |
| | Perfetto | 22.4 s | 5.3 GB | 34 fps |
| 382 MB JSON, 1 million events | perfview | 0.6 s | 0.5 GB | 60 fps |
| | Perfetto | 3.7 s | 1.7 GB | 27 fps |

Try it on yours with `npm run build && npm run bench -- my_trace.json`. It needs Linux and Chrome,
and takes the browser offline before Perfetto gets the trace.

## Development

```
npm install
npm run dev
npm test
npm run build    # to docs/, which the workflow deploys to GitHub Pages
npm run smoke    # the built site, in Chrome
```

[CLAUDE.md](CLAUDE.md) says how it is put together.
