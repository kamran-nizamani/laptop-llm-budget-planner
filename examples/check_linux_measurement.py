"""Linux-only measurement sanity check with a synthetic Python worker, NOT an LLM."""

import json
import subprocess
import sys
import time
from pathlib import Path


def worker():
    buffer = bytearray(32 * (1 << 20))
    for offset in range(0, len(buffer), 4096):
        buffer[offset] = 1
    print('worker_ready', flush=True)
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            label, amount, unit = line.split()
            if unit != 'kB':
                raise RuntimeError('unexpected VmHWM units')
            print(int(amount) * 1024, flush=True)
            return
    raise RuntimeError('VmHWM not reported')


def main():
    if not sys.platform.startswith('linux'):
        raise SystemExit('This diagnostics example requires Linux /proc')
    start = time.perf_counter_ns()
    with subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'],
                          stdout=subprocess.PIPE, text=True) as child:
        marker = child.stdout.readline().strip()
        observed_ns = time.perf_counter_ns() - start
        output, _ = child.communicate(timeout=5)
    if marker != 'worker_ready' or child.returncode:
        raise SystemExit('The synthetic worker failed')
    peak_rss = int(output)
    if peak_rss < 32 * (1 << 20):
        raise SystemExit('Peak RSS did not capture the 32 MiB touched allocation')
    print(json.dumps({
        'evidence': 'synthetic Python worker, not a model or planner profile',
        'process_peak_rss_bytes': peak_rss,
        'process_launch_to_ready_ms': round(observed_ns / 1_000_000, 2),
    }, indent=2))


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        main()
