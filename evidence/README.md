# Real cloud CPU check for the Laptop LLM Budget Planner

This directory contains measured inference records, the local runner, and the planner's JSON output. No weights, executable, credentials, or generated text are included.

**What ran:** 20 fresh llama.cpp b13170 server processes on an AMD EPYC 9V74 cloud CPU, with 2 inference threads and no GPU offload. Each generated all 16 requested tokens from the same 18-token prompt (count includes the model's special token). The 19,077,344-byte TinyStories-15M Q4_0 model has a 128-token context according to this exact GGUF and runtime; the benchmark allocated 128 slots and used F16 K and V. These counts characterize the workload, not text quality.

**What the planner observed:** 20 successful trials; nearest-rank p95 first-token latency **123 ms**; peak process RSS **52,695,040 bytes** (about **50.25 MiB**). For the illustrative 256 MiB process budget and 1,000 ms latency target, the planner returned `within_observed_budget`. The dense KV estimate is 884,736 bytes, not the total RSS.

## Verify the recorded result, offline

Run from the repository root:

```sh
python3 planner.py evidence/cloud-cpu-profile.json
```

It should exit 0. The input carries the exact key and measured observations; rerunning this command checks the budget calculation and replay, not inference or measurement on a different device.

## Reproduce comparable measurements on compatible Linux x86-64

Download the pinned CPU runtime release and the public GGUF, then compare their SHA-256 values before extracting the runtime. They are not needed to replay the supplied result.

| Item | Pinned source | SHA-256 |
|---|---|---|
| CPU runtime | [llama.cpp b13170 Ubuntu x86-64 archive](https://github.com/ggml-org/llama.cpp/releases/download/b13170/llama-b13170-bin-ubuntu-x64.tar.gz) | `f178de154e1cdaea2903ed1f23b76547f534969e7aae31f49a11543432fb58a6` |
| Weights | [ggml-org TinyStories-15M Q4_0 GGUF, pinned revision](https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q4_0.gguf) | `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739` |

```sh
python3 evidence/run_cloud_cpu.py llama-b13170/llama-server stories15M-q4_0.gguf local-measurements.json
python3 planner.py local-measurements.json
```

The runner needs Python 3.11+ and Linux `/proc`, binds only to a private loopback port with a random per-process API token, and stops the server after each run. It uses no remote calls or runtime model downloads. The runner checks the model SHA, the installed server's self-reported pinned
build and commit, the reported single-slot 128-token context, generation counts,
absence of prompt cache reuse, and that the output wasn't truncated. Failed
attempts are retained alongside successful attempts if there is one verified
prompt-token count. If no trial succeeds, or successful trials disagree on that
count, the command exits unsuccessfully without replacing any previous profile.
Check the exit status before using a profile left by an earlier run.

**Timing protocol:** process launch to receipt of the first streamed token ID, including server startup, up to a few milliseconds of readiness polling, model load, prefill, first decode and local IPC. This is a **fresh-process cold workload**, not cold disk cache; OS file caching was not cleared. Peak RSS is Linux process `VmHWM`, read after streaming completes, not total system RAM or allocator reservations. The recorded sample describes one prompt, artifact, runtime and cloud CPU class, not gateway/server concurrency, different models, or your target laptop. The 20-run result is a workflow demonstration, not a general performance prediction.

[llama.cpp pinned server API](https://github.com/ggml-org/llama.cpp/blob/b13170/tools/server/README.md) · [Original TinyStories checkpoint series](https://github.com/karpathy/llama2.c#models)

## Same GGUF, two context settings

`qwen-context-runs.json` keeps raw measurements from two configurations of
the official Qwen3-0.6B Q4_K_M GGUF. The runner was the same Linux CPU
build (llama.cpp b13170), with one slot, two threads, batch and microbatch 32,
and f16 K/V cache. The only setting changed between runs was configured
context: 512 or 4,096 tokens. Each process received the same prompt (17
tokens as reported by the runner) and generated exactly 16 tokens. There
were 20 fresh processes at each context, alternating which context ran first
in each pair. Prompt cache reuse was disabled and token accounting was
checked. The runner's slot context was verified on each trial.

Memory is the process resident high-water mark (Linux VmHWM); timing is
launch to first streamed token, including startup. A fresh process is not
necessarily disk-cache cold. These are cloud CPU results, not a benchmark of
a laptop, system-wide memory, VRAM, answer quality, or every Qwen workload.

The GGUF has 28 layers, eight K/V heads, head dimension 128, and metadata
context length 40,960. Read the checked-in report for the measured peak-RSS
ranges and the illustrative process-memory boundary. That boundary is only
an example between the measured ranges, not a suggested laptop RAM size.
The latency limit for that example is 60 seconds to isolate the memory verdict.

### Reproduce on Linux x86-64

Get the official [Qwen GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/8e42d41f70cb6c571f58c3f31bd9287b372d97cc/Qwen3-0.6B-Q4_K_M.gguf)
and [llama.cpp Ubuntu x64 release archive](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b13170).
The model SHA-256 is `b0638f08417a2d3c8652760462eb5407c6e30173cf9608ad0820757a281eea0e`.
The runner archive SHA-256 is
`f178de154e1cdaea2903ed1f23b76547f534969e7aae31f49a11543432fb58a6`.
Verify the archive before extracting it; both runners separately check the
installed server's self-reported build and commit and the model checksum.
The version query has a five-second timeout; errors, missing identifiers,
conflicting builds and longer commit-prefix matches are rejected before trials.
The summary uses the same complete-identifier check on the recorded banner.
A version banner is not an executable or archive checksum, and these checks
do not independently authenticate the supplied measurements. Neither binary nor weights are
distributed in this project.

```bash
mkdir -p local-qwen-results
python3 evidence/run_qwen_context.py /path/to/llama-server /path/to/model.gguf local-qwen-results/qwen-context-runs.json
python3 evidence/summarize_qwen_context.py local-qwen-results
```

The summary checks recorded build/archive identifiers, fixed flags, generation
settings, readiness deadline, and numeric metrics before deriving a result.
Duplicate JSON fields and non-finite JSON constants are rejected before any
derived output is written, rather than silently accepting the last value.
The CLI requires exactly one results directory and accepts a raw JSON file
of at most 1,000,000 bytes (including whitespace), matching the planner's
input bound. It uses the planner's bounded regular-file reader; named pipes
and nonregular inputs are rejected, while links to ordinary input files remain
supported. Invalid arguments or oversized evidence exit with code 2
without modifying prior derived outputs. Before modifying any derived file,
the CLI checks all three output paths and rejects symbolic links (including
dangling links), multiply linked files and nonregular entries with exit 2. A derived output
that is the target of the raw input symlink is also rejected, even when the
output itself is an ordinary file with only one hard link.
This prevents an accidentally aliased report or request from overwriting the
raw measurement or another linked file. Use an ordinary, exclusively managed
results directory; this preflight is not a filesystem transaction and does not
protect against concurrent path changes or late I/O failures.
These checks establish consistency with the declared study protocol; they do
not authenticate the recorded measurements or independently verify the archive.

The summary refuses to claim different memory fit if there is no whole-MiB
boundary strictly between the observed ranges, above weight-file size, and within the planner's supported RAM budget. The replay first derives the exact whole-MiB interval, then selects the floored midpoint clamped to it; rounding cannot hide a feasible narrow gap. The original recorded comparison still uses 907 MiB.
Use the emitted request files with `python3 planner.py REQUEST.json` when a
separating range exists. A successful rerun replaces the derived report and
request files; if no separating range exists it removes the two obsolete
request files. The raw measurement file and unrelated files are not changed.
Archive a previous result directory if you want to keep its derived outputs.
A failed summary is not a new result: check the command's exit status before
using any files left from an earlier run. New runs are automatically identified by their host
and should not be expected to reproduce the same resource measurements.

### Observed result on this cloud VM

| Context | Peak RSS range (MiB) | p95 launch-to-first-token |
| ---: | ---: | ---: |
| 512 | 711.56 to 712.09 | 1564 ms |
| 4,096 | 1103.55 to 1104.07 | 2578 ms |

The same 378.33 MiB weight file would pass a file-size check at the illustrative 907 MiB process budget. The planner passed the 512-token profile and rejected the 4,096-token profile on measured RSS alone. Both completed 20/20 runs. This threshold was chosen after measuring as a demonstration, not as a held-out prediction.

The first 40-run pilot (retained in `qwen-context-pilot.json`) had one server-readiness timeout at 4,096 with the original polling limit. The result above uses a new 40-run series with a 30-second readiness deadline for both contexts; the pilot was not pooled into its statistics. Startup timing still starts at process launch.

The Qwen replay requires the runner's exact record shape, study scope, integer trial identities and token counts, and nonblank CPU/OS labels even when samples overlap. Validation does not independently authenticate the measurement source.


### Stream record validation

The shared Linux trial runner checks that partial completion events have
boolean stop markers and integer token-ID lists before timing the first token.
Final events must explicitly report no truncation, the requested integer
generation count, a positive integer prompt count and matching uncached
prompt timing counters. Invalid JSON or malformed fields become a controlled
failed trial rather than an accepted measurement or an uncaught JSON/shape
exception. The runner also rejects duplicate fields at any JSON nesting level,
non-finite JSON constants, a terminal event before the first streamed token,
and any additional completion record after the terminal event. A final
record followed by native EOF or the optional `[DONE]` marker is accepted.
Each nonterminal native record must also report integer cumulative decoded
and prompt counts. The decoded count cannot decrease, be smaller than
the number of newly emitted token IDs plus the previous count, or exceed
the requested output length. Prompt counts must agree throughout the stream
and with the terminal count. Counter gaps are allowed because the pinned
server can defer partial events while assembling incomplete UTF-8 text;
the number of emitted IDs need not equal the final decoded count. These checks
enforce record structure, ordering and counter consistency, not the truth of the
server-reported counters.

Malformed HTTP replies during readiness and broken completion connections
are also classified as controlled runtime failures so the Qwen runner can
retain failure rows instead of losing the entire trial series. Socket timeouts
remain timeout failures; this does not establish a total stream deadline or
validate every aspect of HTTP framing. A completed stream is also not enough
to claim a memory measurement: the runner requires exactly one positive
Linux process VmHWM value in kB after streaming. Missing/unreadable status
(e.g. the server exits just after its final event) or an invalid peak is a
controlled runtime failure, never a zero measurement or an uncaught parsing
exception. A synthetic 40-trial Qwen CLI replay verifies that an unreadable
first measurement is retained as a failure, the remaining 39 rows are saved,
and the overall command exits unsuccessfully. This fixture does not replace
or alter the checked-in measurement series.
The offline test uses a synthetic HTTP/SSE
subprocess on loopback and the real trial entry point; it does not run a model
or authenticate the server's counters. The expected field types match the pinned llama.cpp
[native completion serializer](https://github.com/ggml-org/llama.cpp/blob/b03a763b5/tools/server/server-task.cpp) and [partial event generation](https://github.com/ggml-org/llama.cpp/blob/b03a763b5/tools/server/server-context.cpp).


Both Linux evidence-runner commands check their report and sibling
`.failed.log` paths before hashing weights or launching the server.
Inputs must be regular files; output aliases, symlinks, hard-linked
files, nonregular files and missing parent directories are rejected.
Each output is staged in its own directory and replaced only after
writing its bytes; a failed replacement leaves the previous file
intact. This protects ordinary accidental collisions, not hostile
concurrent changes to parent directories. No external model or service
is needed by the path regression tests.
