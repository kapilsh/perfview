# perfview

A viewer for PyTorch profiler traces: Kineto's JSON and cuspy's `.pftrace`. A static site
(React, zustand, Vite) with no server. It exists because Perfetto is busy, so each thing on
screen has to earn its place, but nothing in a trace may go missing.

## How it fits together

    file -> source.js (gzip, zstd) -> chromeTrace.js | pftrace.js -> builder.js -> assemble.js -> model
                                      (in a worker: loadWorker.js)

- `assemble.js` makes the model, and its header explains the one idea the rest relies on:
  events are sorted so each lane is a contiguous, non-overlapping run. Everything after it
  is binary searches, and does not know which format the trace was in.
- Big JSON is read in parts, a thread each, and `merge()` in `builder.js` joins them. A test
  holds the result to be exactly what one thread makes. Unpacked text is kept in buffers,
  not Blobs: `source.js` says why.
- `model.js` answers questions about a model. No React, no DOM, so it can be tested.
- `layout.js` decides rows, `scene.js` paints them with `draw.js`, `colors.js` has the colours.
- `store.js` has the one selection, window, range and search that all tabs share. Tabs are
  in sync because they read the same state. Keep it that way: no tab has its own selection.
- One trace is on screen at a time, on purpose. Its place is put away (`places`) while another is.
- Event args are not parsed on load, only their place in the file is kept (`argsOf`).

## Rules

- **Numbers need an outside witness.** Do not test a number only against our own code. See
  "Is it right?" in the README for what each is checked against. No tolerances to make a
  mismatch pass: find the reason, and if it is on purpose, list it there.
- **Nothing is dropped silently.** Readers call `builder.saw()` for every record.
  `coverage.js` says where each is shown, and a test fails if one has no place.
- **Big traces stay fast.** 2.7 GB and 9 million events should open in about 4 s (`npm run bench`), and a
  frame should cost what is on screen. No objects per event, no loops over `m.n` per frame.
- **Colour means the kind of work**, never the name. The palette was checked for colour
  blindness (see `colors.js`); recheck it if you change it.
- Samples and fixtures are public. Make them with `scripts/make_traces.py`, which removes the
  host name, and look for paths and user names before committing.
- **A profiler feature is supported when a trace that uses it is in the tests.**
  `public/samples/features.json.gz` (`make_traces.py features`) turns on every option there is:
  sync events, memory, NCCL, torch.compile, CUDA graphs, side streams, a failed allocation.
  When PyTorch adds one, add it there and look at what the viewer makes of it.

## To add

- **A new event category**: `CATS` in `kinds.js`. A new *kind* also needs `KIND_LABEL`,
  `GROUP_OF`, `KIND_CLASS` in `colors.js` and `rank` in `assemble.js`.
- **A change in cuspy's `.pftrace`**: field numbers are in `pftrace.js`, from
  `torch/csrc/profiler/cuspy/cuspy_pftrace.cpp`.
- **A tab**: `TABS` in `store.js` and a line in `App.jsx`. The smoke test finds it by itself.
- **An example**: a command in `scripts/make_traces.py`, the file in `public/samples`, an entry in
  `src/samples.js`, then `npm run samples` for the numbers on its card. A test fails until all three agree.

## Before saying it works

    npm run lint && npm test && npm run build && npm run smoke
    uv run scripts/verify.py public/samples/*.gz tests/fixtures/*.json.gz

`npm run smoke -- DIR` saves a screenshot of every tab. Look at them.
