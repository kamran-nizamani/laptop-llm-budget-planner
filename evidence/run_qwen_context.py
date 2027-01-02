"""Linux-only controlled comparison of two contexts on one pinned GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess

from run_cloud_cpu import FLAGS, GEN, trial, validate_runner_paths, write_runner_output

REV = '8e42d41f70cb6c571f58c3f31bd9287b372d97cc'
SHA = 'b0638f08417a2d3c8652760462eb5407c6e30173cf9608ad0820757a281eea0e'
CONTEXTS = (512, 4096)
RUNNER_BUILD = 'build 13170, commit b03a763b5'
RUNNER_ARCHIVE_SHA = 'f178de154e1cdaea2903ed1f23b76547f534969e7aae31f49a11543432fb58a6'
READINESS_SECONDS = 30
SCOPE = 'Linux cloud CPU only; fresh process, not guaranteed disk-cold'
CONTEXT_FLAG = FLAGS.index('-c')
FIXED_FLAGS = FLAGS[:CONTEXT_FLAG] + FLAGS[CONTEXT_FLAG + 2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    server, model = args.server.resolve(), args.model.resolve()
    validate_runner_paths(server, model, args.output)
    version = subprocess.run([str(server), '--version'], capture_output=True, text=True, check=True)
    banner = (version.stdout + version.stderr).strip()
    if RUNNER_BUILD not in banner:
        raise SystemExit('Unexpected llama.cpp build')
    with model.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != SHA:
            raise SystemExit('Unexpected GGUF checksum')
    base = FLAGS.copy()
    slot = CONTEXT_FLAG + 1
    rows = []
    for pair in range(20):
        for context in CONTEXTS if pair % 2 == 0 else CONTEXTS[::-1]:
            flags = base.copy()
            flags[slot] = str(context)
            identity = {'pair': pair + 1, 'context_tokens': context}
            try:
                metrics, count = trial(server, model, args.output.with_suffix('.failed.log'), flags, context, readiness_seconds=READINESS_SECONDS)
                row = {**identity, **metrics, 'prompt_tokens': count, 'output_tokens': GEN['n_predict']}
            except RuntimeError as exc:
                row = {**identity, 'failure': 'runtime_error', 'reason': str(exc)}
            except TimeoutError as exc:
                row = {**identity, 'failure': 'timeout', 'reason': str(exc)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    cpu = re.search(r'^model name\s*:\s*(.+)$', Path('/proc/cpuinfo').read_text(), re.M)[1]
    result = {
        'scope': SCOPE,
        'runner_banner': banner,
        'runner_release_sha256': RUNNER_ARCHIVE_SHA,
        'cpu': f'{cpu}; {len(os.sched_getaffinity(0))} logical CPUs in affinity; cloud VM',
        'os': f"{platform.freedesktop_os_release().get('PRETTY_NAME', platform.system())}; kernel {platform.release()}; {platform.machine()}",
        'model_revision': REV, 'model_sha256': SHA, 'model_file_bytes': model.stat().st_size,
        'fixed_flags_except_context': FIXED_FLAGS,
        'generation': GEN, 'readiness_deadline_seconds': READINESS_SECONDS,
        'samples': rows,
    }
    write_runner_output(args.output, (json.dumps(result, indent=2)+'\n').encode('utf-8'))
    if any('failure' in row for row in rows):
        raise SystemExit('One or more runs failed; failure records were retained')
    if len({row['prompt_tokens'] for row in rows}) != 1:
        raise SystemExit('Prompt token count differed across trials')


if __name__ == '__main__':
    main()
