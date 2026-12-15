# Laptop LLM Budget Planner

Screen one **CPU-only, single-sequence, dense decoder** configuration against a RAM budget and a first-token latency target. The planner combines a transparent KV-cache estimate with your measured runs from the **exact** workload. It won't recommend a configuration based on a model filename, its weight-file size, a different laptop, or an estimate alone.

## Try it

Python 3.10+; no third-party dependencies, internet, weights or API key needed.


### Local browser app

```sh
python3 web_app.py
```

Open **http://127.0.0.1:8765/** (Windows: `py -3 web_app.py`). Pick a measured cloud example, choose the estimate-only example, or import your own validated planner JSON request (up to 1,000,000 bytes). User bundles use the same request schema and validation as the CLI; see the example files and input contract below. Change the hardware/workload or the budget and evaluate again. Export the decision, its reason, and profile provenance as JSON. Use `--port 8766` if the default port is busy.

The app runs the same Python engine as the CLI; it does not run a model or collect new measurements. The bundled examples measure specific cloud Linux configurations, not your laptop. A different CPU, runtime or context does not inherit those measurements. Uploads are handled in memory on loopback; the app has no telemetry, filesystem persistence, or external requests. Run it only on a trusted local account, not as a public service. Ctrl+C stops it.

### CLI

```sh
python3 planner.py examples/qwen-cpu-estimate.json
python3 -m unittest discover -s tests -v
```

On Windows, use `py -3` instead of `python3` if needed. The included example reports an estimated **48 MiB** of F16 KV storage at 4,096 allocated context slots but exits **3**, because there is no exact hardware profile. This isn't a crash or a claim about model fit.

For a real measured example, run:

```sh
python3 planner.py evidence/cloud-cpu-profile.json
```

The bundled profile came from 20 local TinyStories-15M sessions on one cloud CPU. Replay recomputes the result, not another hardware measurement. See [the measured benchmark and reproduction instructions](evidence/README.md).

| Exit | Meaning |
|---|---|
| 0 | `within_observed_budget`: at least 20 exact, successful, user-labeled measured runs; observed max peak RSS and nearest-rank p95 TTFT are within budget |
| 1 | `over_budget`: context does not fit, or a measured memory or latency statistic exceeds budget |
| 2 | Invalid JSON or inputs, or the file could not be read |
| 3 | `not_verified`: missing exact match, synthetic data, insufficient runs or one or more failed attempts despite no recorded budget overage |

Output is JSON on stdout for exit 0, 1 or 3. Input errors are reported on stderr.

## Make a profile for your laptop

1. Copy the example. Fill in the CPU, memory configuration (as part of `cpu`), OS, exact runtime version/flags, model revision and artifact SHA-256. Record your batch size, thread count, context capacity, cache type and prompt/output token counts. These must match the actual run: prompt length includes the chat template and any special tokens. Make `workload_id` identify the prompt/control suite, generation settings, and measurement protocol without sharing the prompt contents. This planner assumes a single sequence and no GPU offload.
2. Decide if you're testing cold or warm serving: document whether model loading is part of the clock. Don't mix these timings. Choose representative prompts, record first-token time in whole milliseconds (round upward) from the agreed request point, and record process peak RSS in bytes over the entire run including loading and decoding. For a single fresh process, a platform peak working set/high-water mark can be used rather than one instantaneous RSS sample. Warm-start RSS requires controlled independent repetitions or a sampler scoped to each recorded run. Track other processes separately with a RAM reserve.
3. Add an object to `profiles` with `workload` (an exact copy of the fields and values), `provenance` (set to `"measured"` only for real measured runs), `source` (a short description of where the measurement logs came from), and `runs` (list of records). Each successful record needs `peak_rss_bytes` and `ttft_ms`. An unsuccessful attempt can be recorded as `{"failure":"oom"}`, `{"failure":"timeout"}`, or `{"failure":"runtime_error"}`. Don't discard failures to obtain a passing profile. A smaller number of observations can still uncover an overage; it can't recommend a fit. Keep the complete records and your protocol.
4. Set `budget.ram_mib`, `budget.reserve_mib`, and `budget.max_ttft_ms`, then run `python3 planner.py local-measurements.json`. A budget is `ram_mib - reserve_mib`; 1 MiB = 1,048,576 bytes. For normal use, plan to stay below the threshold with reserve rather than targeting the exact boundary.

Portable example JSON shows the structure without deceptive placeholder measurements. The tests generate synthetic profiles solely to exercise decision branches. The CLI trusts your provenance labels and cannot independently authenticate benchmark logs.

### Optional measurement sanity check (Linux)

```sh
python3 examples/check_linux_measurement.py
```

This starts a small fresh Python worker, touches a 32 MiB allocation, verifies that Linux `VmHWM` observes it, and reports elapsed process launch to the worker's ready marker. It is a check of the measurement workflow, **not** TTFT, not a model run, and not a planner profile. There are no weights to download. For actual inference, measure the inference runtime using its own timing or a client that timestamps the first generated token.

## Architecture, sources and limitations

`JSON input → validation → exact profile match → budget screening → JSON report + exit code`.

Dense KV cache estimate: `2 × layers × KV heads × head dimension × bytes per value × allocated context slots`. The leading 2 is for keys and values. In the sample, Qwen's [pinned config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) gives 24 layers, 2 KV heads, hidden size 896 and 14 attention heads, so head dimension is 64. The [llama.cpp CLI documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md) distinguishes context and batch sizes from K/V cache types. This planner requires identical K/V storage types and accepts only F32, F16 and BF16. It uses the configured full context, not just the prompt length, for the estimate.

This formula is not a total RAM estimate: it excludes weights, runtime buffers, allocator/cache padding, fragmentation, mmap, and system overhead, and doesn't model optimized layouts, sliding-window effects, shared prefixes, or GPU memory. The model maximum you enter is a planning constraint, not a guarantee that the runtime implements that capacity. Observed RSS is process-scoped and working set can change; other processes, swap and thermal throttling can change results. A sample p95 is a descriptive statistic (sorted rank `ceil(0.95 × n)`); 20 trials is an engineering screening rule, not a statistical guarantee. The bundled evidence measures inference for one tiny model and one cloud CPU workload only; it demonstrates no cross-device transfer. No estimate-only decision is called a fit.

### Production follow-up

Collect independent warm/cold sweeps on the target hardware, pin model and runtime versions, compare a file-size-only baseline and observed-profile screening against held-out repeats, and report false admissions, false rejections, and unknowns separately. Add GPU or unified-memory support only after separately validating platform-specific accounting.

### Controlled context-size comparison

See [Qwen same-file CPU evidence](evidence/README.md#same-gguf-two-context-settings)
for a controlled 512-versus-4,096 context measurement. It checks the same
model, prompt and CPU settings against both contexts and keeps the original
TinyStories smoke test separate.

### Browser smoke check (optional)

The application has no Playwright dependency. To repeat the Chromium-only check, install Playwright in a separate test environment, run `python -m playwright install chromium`, then `python checks/browser_check.py`. Set `CHROMIUM_EXECUTABLE_PATH` to use a locally installed Chromium instead. The check boots a temporary loopback app, exercises an imported bundle and measures viewport overflow; it does not benchmark a model.
