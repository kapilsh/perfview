"""Record the example traces on a real GPU.

    python scripts/make_traces.py kineto  OUT_DIR    # any torch
    python scripts/make_traces.py starved OUT_DIR    # GPU waiting on a slow input pipeline
    python scripts/make_traces.py ranks   OUT_DIR    # two DDP ranks (gloo, one GPU)
    python scripts/make_traces.py cuspy   OUT_DIR    # torch nightly + cupti-python
    python scripts/make_traces.py graphs  OUT_DIR    # the same with CUDA graphs; also cuda-bindings
    python scripts/make_traces.py features OUT_DIR   # every option at once: sync events, NCCL, torch.compile, OOM
    python scripts/make_traces.py compiled OUT_DIR   # the training step under torch.compile
    python scripts/make_traces.py sync     OUT_DIR   # a .item() per parameter in every step
    python scripts/make_traces.py overlap  OUT_DIR   # cuspy: copying the next batch while computing on this one
    python scripts/make_traces.py megakernel OUT_DIR # cuspy: an MLP as 32 kernels, then as one Triton kernel

The tests check the viewer against these (see "Is it right?" in the README):
- `kineto` also saves PyTorch's own key_averages() of the same capture.
- `cuspy` and `graphs` write one capture window twice, as .pftrace.gz and as .json.gz.
Both extras belong in tests/fixtures.
"""

import glob
import gzip
import json
import os
import sys
import time

# Inductor's default cache is under /tmp/torchinductor_$USER, and kernel paths go into the trace.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function, schedule

ACTS = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
AVERAGES = [
    "key", "count", "cpu_time_total", "self_cpu_time_total", "device_time_total", "self_device_time_total",
    "cpu_memory_usage", "self_cpu_memory_usage", "device_memory_usage", "self_device_memory_usage", "is_user_annotation",
]


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.heads = heads

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.norm2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab=8192, dim=512, depth=4, heads=8):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.head = nn.Linear(dim, vocab)

    def forward(self, idx):
        x = self.embed(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(x)


def batch(n=16, t=256):
    return torch.randint(0, 8192, (n, t + 1))


def train_step(model, opt, data):
    data = data.cuda(non_blocking=True)
    with record_function("forward"):
        logits = model(data[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), data[:, 1:].flatten())
    with record_function("backward"):
        loss.backward()
    opt.step()
    opt.zero_grad()
    return loss


def run(path, *, slow_input=0.0, depth=4, wrap=None, steps=3, averages=False, after=None, **kw):
    sched = schedule(wait=0, warmup=2, active=steps, repeat=1)

    def save(p):
        p.export_chrome_trace(path)
        if averages:
            with open(path.replace(".json.gz", ".averages.json"), "w") as f:
                json.dump([{k: getattr(e, k) for k in AVERAGES} for e in p.key_averages()], f, indent=0)

    # Made before the model: cuspy notes how a CUDA graph's nodes depend on each other as it is captured.
    prof = profile(activities=ACTS, schedule=sched, on_trace_ready=save, **kw)
    torch.manual_seed(0)
    model = TinyGPT(depth=depth).cuda()
    if wrap:
        model = wrap(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(3):
        train_step(model, opt, batch())
    with prof:
        for _ in range(2 + steps):
            with record_function("load batch"):
                data = batch()
                time.sleep(slow_input)
            loss = train_step(model, opt, data)
            if after:
                after(model)
            loss.item()  # as a loop that logs does; also keeps the GPU work inside the window
            prof.step()
    print(path, os.path.getsize(path) // 1024, "KiB")


def scrub(out):
    """Drop what names the machine the traces were recorded on."""
    for path in glob.glob(f"{out}/*.json.gz"):
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        data.pop("host_name", None)
        data["traceName"] = os.path.basename(path)
        with gzip.open(path, "wt") as f:
            json.dump(data, f, separators=(",", ":"))


def ranks(rank, out):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    run(f"{out}/ddp-rank{rank}.json.gz", depth=2, steps=2, wrap=lambda m: DDP(m, device_ids=[0]))
    dist.destroy_process_group()


def graphed(model):
    """The whole model as CUDA graphs, one forward and one backward, its blocks named."""
    from torch.cuda.graph_annotations import mark_kernels

    def named(name, forward):
        def call(x):
            with mark_kernels(name):
                return forward(x)

        return call

    for i, b in enumerate(model.blocks):
        b.forward = named(f"block {i}", b.forward)
    return torch.cuda.make_graphed_callables(model, (batch()[:, :-1].cuda(),), enable_annotations=True)


def record(path, step, *, steps=3, **kw):
    """Profile `steps` calls of step(), after warming it up."""
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    sched = schedule(wait=0, warmup=2, active=steps, repeat=1)
    with profile(activities=ACTS, schedule=sched, on_trace_ready=lambda p: p.export_chrome_trace(path), **kw) as prof:
        for _ in range(2 + steps):
            step()
            prof.step()
    print(path, os.path.getsize(path) // 1024, "KiB")


def overlap(path, **kw):
    """Each step copies the next batch in on a second stream while the first computes."""
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(4096, 4096) for _ in range(4)]).cuda()
    host = [torch.randn(2048, 4096).pin_memory() for _ in range(2)]
    copies = torch.cuda.Stream()
    state = {"x": host[0].cuda(), "n": 0}

    def step():
        state["n"] += 1
        with torch.cuda.stream(copies), record_function("copy in the next batch"):
            nxt = host[state["n"] % 2].cuda(non_blocking=True)
        with record_function("compute on this one"):
            loss = model(state["x"]).float().pow(2).mean()
        torch.cuda.current_stream().wait_stream(copies)
        nxt.record_stream(torch.cuda.current_stream())
        state["x"] = nxt
        loss.item()

    record(path, step, **kw)


def megakernel(path, **kw):
    """An MLP for a few vectors, as eager PyTorch launches it and as one kernel."""
    import triton
    import triton.language as tl

    @triton.jit
    def mlp(x, w, b, out, scratch, LAYERS: tl.constexpr, D: tl.constexpr, BK: tl.constexpr):
        # One program per vector carries it through every layer, so nothing returns to the CPU.
        row = tl.program_id(0)
        offs = tl.arange(0, D)
        h = tl.load(x + row * D + offs)
        s = scratch + row * D
        for layer in range(LAYERS):
            tl.store(s + offs, h)
            tl.debug_barrier()
            acc = tl.load(b + layer * D + offs)
            for k0 in range(0, D, BK):
                kk = k0 + tl.arange(0, BK)
                acc += tl.sum(tl.load(w + layer * D * D + offs[:, None] * D + kk[None, :]) * tl.load(s + kk)[None, :], axis=1)
            tl.debug_barrier()
            h = tl.maximum(acc, 0.0)
        tl.store(out + row * D + offs, h)

    layers, d, rows = 16, 512, 8
    torch.manual_seed(0)
    w = torch.randn(layers, d, d, device="cuda") / d**0.5
    b = torch.randn(layers, d, device="cuda") * 0.1
    x = torch.randn(rows, d, device="cuda")
    scratch = torch.empty_like(x)

    def eager(h):
        for layer in range(layers):
            h = F.relu(F.linear(h, w[layer], b[layer]))
        return h

    def fused(h):
        out = torch.empty_like(h)
        mlp[(rows,)](h, w, b, out, scratch, LAYERS=layers, D=d, BK=32)
        return out

    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.allclose(eager(x), fused(x), atol=1e-4, rtol=1e-4)

    def step():
        with record_function(f"eager: {2 * layers} kernels"):
            a = eager(x)
        with record_function("megakernel: 1 kernel"):
            c = fused(x)
        (a - c).abs().max().item()

    record(path, step, **kw)


def cuspy(path, fn=None, **kw):
    from torch._C._profiler import _ExperimentalConfig
    from torch.profiler._cuspy.observers import profiler as obs

    merge = obs.merge_trace_window_into_chrome_trace

    def both(cpu, path, window, **kw):
        kw["trace_name"] = os.path.basename(path)  # or it is the whole path
        with open(cpu) as f:  # the .pftrace carries this file's metadata along
            data = json.load(f)
        data.pop("host_name", None)
        with open(cpu, "w") as f:
            json.dump(data, f)
        merge(cpu, path, window, **kw)
        merge(cpu, str(path).replace(".pftrace.gz", ".json.gz"), window, **kw)

    obs.merge_trace_window_into_chrome_trace = both
    cfg = {"backend": "cuspy", "enable_environment_counters": True, "enable_cuda_sync_events": True, "enable_graph_dependencies": True}
    (fn or run)(path, with_stack=True, record_shapes=True, experimental_config=_ExperimentalConfig(custom_profiler_config=json.dumps(cfg)), **kw)


def features(path):
    """A little of everything the profiler can record, in one Kineto trace."""
    import torch.distributed as dist
    from torch._C._profiler import _ExperimentalConfig

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29512")
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda:0"))
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(512, 1024), nn.GELU(), nn.Linear(1024, 512)).cuda()
    compiled = torch.compile(lambda x: torch.sin(x) * x.cos() + 1)
    side = torch.cuda.Stream()
    static = torch.randn(256, 512, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):  # captures warm up off the default stream
        model(static)
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        model[0](static)

    def step():
        x = torch.randn(256, 512).pin_memory().cuda(non_blocking=True)
        model(x).sum().backward()
        compiled(x)
        torch.empty(1 << 20, dtype=torch.uint8, device="cuda").zero_()
        done = torch.cuda.Event()
        with torch.cuda.stream(side):  # work on a second stream that the first waits for
            y = (x @ x.T).relu()
            done.record(side)
        torch.cuda.current_stream().wait_event(done)
        done.synchronize()
        side.synchronize()
        dist.all_reduce(torch.ones(1 << 16, device="cuda"))
        graph.replay()
        y.cpu()
        try:
            torch.empty(1 << 45, dtype=torch.uint8, device="cuda")
        except torch.OutOfMemoryError:
            pass
        torch.cuda.synchronize()

    step()
    prof = profile(
        activities=ACTS, schedule=schedule(wait=0, warmup=1, active=2), on_trace_ready=lambda p: p.export_chrome_trace(path),
        record_shapes=True, with_stack=True, with_flops=True, with_modules=True, profile_memory=True,
        experimental_config=_ExperimentalConfig(enable_cuda_sync_events=True),
    )
    with prof:
        for _ in range(3):
            with record_function("step body"):
                step()
            prof.step()
    dist.destroy_process_group()
    print(path, os.path.getsize(path) // 1024, "KiB")


if __name__ == "__main__":
    what, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    if what == "kineto":
        run(f"{out}/kineto.json.gz", with_stack=True, record_shapes=True, profile_memory=True, averages=True)
    elif what == "starved":
        run(f"{out}/starved.json.gz", slow_input=0.03, with_stack=True)
    elif what == "ranks":
        import torch.multiprocessing as mp

        mp.spawn(ranks, (out,), nprocs=2)
    elif what == "cuspy":
        cuspy(f"{out}/cuspy.pftrace.gz")
    elif what == "graphs":
        cuspy(f"{out}/graphs.pftrace.gz", wrap=graphed)
    elif what == "features":
        features(f"{out}/features.json.gz")
    elif what == "compiled":
        run(f"{out}/compiled.json.gz", wrap=torch.compile, with_stack=True)
    elif what == "sync":
        run(f"{out}/sync.json.gz", with_stack=True, after=lambda model: [p.norm().item() for p in model.parameters()])
    elif what == "overlap":
        cuspy(f"{out}/overlap.pftrace.gz", overlap)
    elif what == "megakernel":
        cuspy(f"{out}/megakernel.pftrace.gz", megakernel)
    scrub(out)
