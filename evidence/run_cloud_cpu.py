"""One pinned model CPU inference check, Linux; no remote requests."""
import argparse
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner import no_nonfinite, unique_fields

PROMPT = 'Once upon a time in a small village, there was a curious child named Sam.'
GEN = {'prompt': PROMPT, 'n_predict': 16, 'stream': True, 'return_tokens': True,
       'temperature': 0, 'seed': 42, 'cache_prompt': False, 'ignore_eos': True}
MODEL_REV = '499bc8821c6b12b4e53c5bffcb21ec206f212d81'
MODEL_SHA = '66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739'
RUNNER_BUILD_NUMBER = '13170'
RUNNER_COMMIT = 'b03a763b5'
RUNNER_BUILD = f'build {RUNNER_BUILD_NUMBER}, commit {RUNNER_COMMIT}'
MODEL_SOURCE = f'https://huggingface.co/ggml-org/models/blob/{MODEL_REV}/tinyllamas/stories15M-q4_0.gguf'
FLAGS = ['-ngl','0','-t','2','-tb','2','-c','128','-b','32','-ub','32',
         '-np','1','-ctk','f16','-ctv','f16','--host','127.0.0.1','--no-ui']


def matches_runner_build(banner):
    # Compare complete identifiers, not a substring of a newer commit or a
    # conflicting version record. A reported banner is not binary attestation.
    if not isinstance(banner, str):
        return False
    identifiers = re.findall(r'\bbuild ([0-9]+), commit ([0-9a-fA-F]+)\b', banner)
    return bool(identifiers) and set(identifiers) == {(RUNNER_BUILD_NUMBER, RUNNER_COMMIT)}


def verified_runner_banner(server):
    try:
        version = subprocess.run([str(server), '--version'], capture_output=True,
                                 text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise SystemExit('Could not verify llama.cpp build') from exc
    banner = '\n'.join(part.strip() for part in (version.stdout, version.stderr) if part.strip())
    if not matches_runner_build(banner):
        raise SystemExit('Unexpected llama.cpp build')
    return banner


def validate_output(path):
    if not path.parent.is_dir():
        raise ValueError(f'Output directory does not exist: {path.parent}')
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise ValueError(f'Output must be a regular, unshared file: {path}')
    return metadata


def validate_runner_paths(server, model, output):
    try:
        protected = [source.stat() for source in (server, model)]
        if any(not stat.S_ISREG(source.st_mode) for source in protected):
            raise ValueError('Server and model must be regular files')
        for path in (output, output.with_suffix('.failed.log')):
            metadata = validate_output(path)
            if metadata and any(os.path.samestat(metadata, source) for source in protected):
                raise ValueError(f'Output aliases a runner input: {path}')
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Unsafe runner path: {exc}') from exc


def write_runner_output(path, data):
    # Stage bytes in the same directory, then replace the name rather than
    # truncating an existing inode (which may have acquired another alias).
    validate_output(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.runner-',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def port_available():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def peak_rss_bytes(pid):
    # A final SSE record does not guarantee the process is still measurable.
    # Read bytes so an unrelated non-UTF-8 process name cannot spoil VmHWM.
    try:
        status = Path(f'/proc/{pid}/status').read_bytes()
    except OSError as exc:
        raise RuntimeError('Could not read Linux VmHWM') from exc
    fields = [line for line in status.splitlines() if line.startswith(b'VmHWM:')]
    match = re.fullmatch(rb'VmHWM:[ \t]+([0-9]{1,20})[ \t]+kB', fields[0]) if len(fields) == 1 else None
    if match is None or int(match[1]) <= 0:
        raise RuntimeError('Missing or invalid Linux VmHWM')
    return int(match[1]) * 1024


def trial(server, model, debug, flags=None, expected_context=None, readiness_seconds=None):
    port = port_available()
    auth = secrets.token_urlsafe(24)
    headers = {'Authorization': 'Bearer ' + auth}
    previous = {k: v for k,v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
    with tempfile.TemporaryFile() as logs:
        start = time.perf_counter_ns()
        with subprocess.Popen([str(server), '-m', str(model), '--port', str(port), '--api-key', auth, *(FLAGS if flags is None else flags)],
                              stdout=logs, stderr=logs, env=previous) as process:
            try:
                first = None
                final = None
                partial_predicted = 0
                partial_prompt = None
                deadline = None if readiness_seconds is None else time.monotonic() + readiness_seconds
                attempts = 0
                while (attempts < 400 if deadline is None else time.monotonic() < deadline):
                    attempts += 1
                    if process.poll() is not None:
                        raise RuntimeError('llama-server stopped before health check')
                    conn = HTTPConnection('127.0.0.1', port, timeout=1)
                    try:
                        conn.request('GET', '/health', headers=headers)
                        response = conn.getresponse()
                        response.read()
                        if response.status == 200:
                            break
                    except (OSError, TimeoutError):
                        pass
                    except HTTPException as exc:
                        raise RuntimeError('Health HTTP transport failure') from exc
                    finally:
                        conn.close()
                    time.sleep(0.005)
                else:
                    raise TimeoutError('llama-server readiness timeout')

                conn = HTTPConnection('127.0.0.1', port, timeout=5)
                try:
                    conn.request('POST', '/completion', json.dumps(GEN),
                                 headers={**headers, 'Content-Type': 'application/json'})
                    response = conn.getresponse()
                    if response.status != 200:
                        raise RuntimeError(f'completion returned {response.status}')
                    for line in response:
                        if not line.startswith(b'data: '):
                            continue
                        payload = line[6:].strip()
                        if payload == b'[DONE]':
                            break
                        try:
                            event = json.loads(payload.decode('utf-8'), object_pairs_hook=unique_fields,
                                               parse_constant=no_nonfinite)
                        except (ValueError, RecursionError) as exc:
                            raise RuntimeError('Invalid completion JSON') from exc
                        if not isinstance(event, dict) or type(event.get('stop')) is not bool:
                            raise RuntimeError('Invalid completion event')
                        if final is not None:
                            raise RuntimeError('Completion event received after final record')
                        if event['stop']:
                            if first is None:
                                raise RuntimeError('Final record received before a streamed token')
                            final = event
                        else:
                            tokens = event.get('tokens')
                            if not isinstance(tokens, list) or any(
                                    type(token) is not int or token < 0 for token in tokens):
                                raise RuntimeError('Invalid streamed token IDs')
                            # Native partial records include cumulative decoded
                            # and prompt counts. The serializer can omit a partial
                            # event while a Unicode character is incomplete, so
                            # allow gaps, not impossible counter regressions.
                            step, prompt = event.get('tokens_predicted'), event.get('tokens_evaluated')
                            if (type(step) is not int or type(prompt) is not int or prompt <= 0
                                    or not partial_predicted + len(tokens) <= step <= GEN['n_predict']
                                    or (partial_prompt is not None and prompt != partial_prompt)):
                                raise RuntimeError('Inconsistent streamed completion counts')
                            partial_predicted, partial_prompt = step, prompt
                            if first is None and tokens:
                                first = time.perf_counter_ns()
                    if first is None or final is None:
                        raise RuntimeError('No streamed tokens or final completion event')
                    timings = final.get('timings')
                    predicted, evaluated = final.get('tokens_predicted'), final.get('tokens_evaluated')
                    if (final.get('truncated') is not False
                            or type(predicted) is not int or predicted != GEN['n_predict']
                            or type(evaluated) is not int or evaluated <= 0
                            or evaluated != partial_prompt
                            or not isinstance(timings, dict)
                            or type(timings.get('cache_n')) is not int or timings['cache_n'] != 0
                            or type(timings.get('prompt_n')) is not int or timings['prompt_n'] != evaluated):
                        raise RuntimeError('Unexpected completion counts, cached prompt, or truncation')
                except TimeoutError:
                    raise
                except (HTTPException, OSError) as exc:
                    raise RuntimeError('Completion HTTP transport failure') from exc
                finally:
                    conn.close()
                if expected_context is not None:
                    logs.seek(0)
                    log_text = logs.read().decode('utf-8', errors='replace')
                    if not re.search(r'n_slots = 1, n_ctx_slot = ' + str(expected_context) + r'\b', log_text):
                        raise RuntimeError('Requested slot count or context did not match runner log')
                peak = peak_rss_bytes(process.pid)
                return {
                    'peak_rss_bytes': peak, 'ttft_ms': math.ceil((first-start)/1_000_000)
                }, final['tokens_evaluated']
            except Exception:
                logs.seek(0)
                write_runner_output(debug, logs.read())
                raise
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--runs', type=int, default=20, choices=range(1, 101))
    args = parser.parse_args()
    server, model = args.server.resolve(), args.model.resolve()
    validate_runner_paths(server, model, args.output)
    with model.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != MODEL_SHA:
            raise SystemExit('Weight SHA-256 mismatch')
    verified_runner_banner(server)
    cpuinfo = Path('/proc/cpuinfo').read_text()
    cpu = re.search(r'^model name\s*:\s*(.+)$', cpuinfo, re.MULTILINE)[1]
    desc = platform.freedesktop_os_release().get('PRETTY_NAME', platform.system())
    result = []
    prompt_counts = set()
    for _ in range(args.runs):
        try:
            row, count = trial(server, model, args.output.with_suffix('.failed.log'), expected_context=128)
            prompt_counts.add(count)
        except TimeoutError as exc:
            row = {'failure': 'timeout'}
            print(f'Timeout: {exc}')
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            row = {'failure': 'runtime_error'}
            print(f'Failed run: {exc}')
        result.append(row)
        print(json.dumps(row), flush=True)
    if len(prompt_counts) != 1:
        raise SystemExit(f'Expected one verified prompt token count, got {prompt_counts}')
    count = prompt_counts.pop()
    workload = {
        'cpu': f'{cpu}; {len(os.sched_getaffinity(0))} logical CPUs in affinity; cloud VM',
        'os': f'{desc}; kernel {platform.release()}; {platform.machine()}',
        'runtime': 'llama.cpp b13170 ubuntu-x64; CPU-only mmap default; -c128 -b32 -ub32 -np1',
        'model_revision': MODEL_REV, 'artifact_sha256': MODEL_SHA, 'threads': 2,
        'prompt_tokens': count, 'output_tokens': GEN['n_predict'], 'context_tokens': 128,
        'batch_tokens': 32, 'workload_id': 'fresh-server-sse-v1:'+hashlib.sha256(
            json.dumps(GEN,sort_keys=True).encode()).hexdigest(),
        'state': 'cold', 'cache_dtype': 'f16',
    }
    bundle = {
        'model': {'revision': MODEL_REV, 'layers': 6, 'key_value_heads': 6,
                  'head_dim': 48, 'model_context_tokens': 128, 'source': MODEL_SOURCE},
        'workload': workload,
        'budget': {'ram_mib': 512, 'reserve_mib': 256, 'max_ttft_ms': 1000},
        'profiles': [{'workload': workload, 'provenance': 'measured', 'source':
                      'Fresh local llama-server process; SSE first emitted token; Linux VmHWM.',
                      'runs': result}],
    }
    write_runner_output(args.output, (json.dumps(bundle, indent=2)+'\n').encode('utf-8'))


if __name__ == '__main__':
    main()
