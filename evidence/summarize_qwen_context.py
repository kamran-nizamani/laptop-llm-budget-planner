"""Build two planner requests from the fixed-length Qwen study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner import (MAX_INPUT_BYTES, MAX_RAM_MIB, as_object, evaluate, label, no_nonfinite,
                     number, percentile95, read_profile_bundle, unique_fields)
from run_cloud_cpu import matches_runner_build
from run_qwen_context import (
    CONTEXTS, FIXED_FLAGS, GEN, READINESS_SECONDS, REV, RUNNER_ARCHIVE_SHA,
    SCOPE, SHA,
)

MIB = 1024**2


def summarize(raw):
    as_object(raw, {'scope', 'runner_banner', 'runner_release_sha256', 'cpu', 'os',
                    'model_revision', 'model_sha256', 'model_file_bytes',
                    'fixed_flags_except_context', 'generation', 'readiness_deadline_seconds',
                    'samples'}, 'evidence')
    if raw['scope'] != SCOPE:
        raise ValueError('unexpected study scope')
    label(raw['cpu'], 'cpu')
    label(raw['os'], 'os')
    number(raw['readiness_deadline_seconds'], 'protocol readiness_deadline_seconds',
           lower=READINESS_SECONDS, upper=READINESS_SECONDS)
    if raw['model_revision'] != REV or raw['model_sha256'] != SHA:
        raise ValueError('unexpected model provenance')
    banner = raw.get('runner_banner')
    if (not matches_runner_build(banner)
            or raw.get('runner_release_sha256') != RUNNER_ARCHIVE_SHA):
        raise ValueError('unexpected runner provenance')
    # Do not label altered runtime or generation settings as the pinned study.
    if (raw.get('fixed_flags_except_context') != FIXED_FLAGS
            or json.dumps(raw.get('generation'), sort_keys=True) != json.dumps(GEN, sort_keys=True)
            or raw.get('readiness_deadline_seconds') != READINESS_SECONDS):
        raise ValueError('unexpected experiment protocol')
    number(raw['model_file_bytes'], 'model_file_bytes')
    rows = raw['samples']
    if (not isinstance(rows, list) or len(rows) != 40
            or any(isinstance(row, dict) and 'failure' in row for row in rows)):
        raise ValueError('expected 40 successful runs')
    for row in rows:
        as_object(row, {'pair', 'context_tokens', 'peak_rss_bytes', 'ttft_ms',
                        'prompt_tokens', 'output_tokens'}, 'trial')
        number(row['pair'], 'pair', upper=20)
        number(row['context_tokens'], 'context_tokens', upper=max(CONTEXTS))
        number(row['prompt_tokens'], 'prompt_tokens', lower=0)
        number(row['output_tokens'], 'output_tokens', lower=0)
    expected_order = [(pair, c) for pair in range(1, 21)
                      for c in (CONTEXTS if pair % 2 else CONTEXTS[::-1])]
    if [(r['pair'], r['context_tokens']) for r in rows] != expected_order:
        raise ValueError('invalid or missing paired trial')
    if {r['prompt_tokens'] for r in rows} != {17} or {r['output_tokens'] for r in rows} != {16}:
        raise ValueError('different token counts')
    # Validate every metric even when no separating budget can be computed.
    for row in rows:
        number(row['peak_rss_bytes'], 'peak_rss_bytes')
        number(row['ttft_ms'], 'ttft_ms', lower=0)
    grouped = {c: [{k: r[k] for k in ('peak_rss_bytes', 'ttft_ms')} for r in rows
                   if r['context_tokens'] == c] for c in CONTEXTS}
    stats = {}
    for c, runs in grouped.items():
        rss = [r['peak_rss_bytes'] for r in runs]
        stats[c] = {'max_peak_rss_bytes': max(rss), 'min_peak_rss_bytes': min(rss),
                    'median_peak_rss_bytes': statistics.median(rss),
                    'p95_launch_to_first_token_ms': percentile95([r['ttft_ms'] for r in runs])}

    def write_requests(budget_mib):
        work = {c: {
            'cpu': raw['cpu'], 'os': raw['os'], 'runtime':
            f'llama.cpp b13170 ubuntu-x64; CPU-only; -c{c} -b32 -ub32 -np1',
            'model_revision': REV, 'artifact_sha256': SHA, 'threads': 2,
            'prompt_tokens': 17, 'output_tokens': 16, 'context_tokens': c,
            'batch_tokens': 32, 'state': 'cold', 'cache_dtype': 'f16',
            'workload_id': 'qwen-same-file-v1:' + hashlib.sha256(
                json.dumps(raw['generation'], sort_keys=True).encode()).hexdigest(),
        } for c in CONTEXTS}
        model = {'revision': REV, 'layers': 28, 'key_value_heads': 8, 'head_dim': 128,
                 'model_context_tokens': 40960, 'source':
                 f'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/{REV}/Qwen3-0.6B-Q4_K_M.gguf'}
        profiles = [{'workload': work[c], 'provenance': 'measured',
                     'source': 'Authenticated local fresh llama-server process; SSE and Linux VmHWM.',
                     'runs': grouped[c]} for c in CONTEXTS]
        return {c: {'model': model, 'workload': work[c], 'profiles': profiles,
                    'budget': {'ram_mib': budget_mib, 'reserve_mib': 0, 'max_ttft_ms': 60000}} for c in CONTEXTS}

    low, high = (stats[c] for c in CONTEXTS)
    left = max(low['max_peak_rss_bytes'], raw['model_file_bytes'])
    right = high['min_peak_rss_bytes']
    # Find the entire admissible integer interval first. Flooring a midpoint
    # alone can miss a real boundary in a narrow gap. Preserve the original
    # midpoint when admissible, otherwise clamp to the closest feasible value.
    minimum = left // MIB + 1
    maximum = min((right - 1) // MIB, MAX_RAM_MIB)
    if minimum <= maximum:
        budget = max(minimum, min((left + right) // (2 * MIB), maximum))
        requests = write_requests(budget)
        decisions = {str(c): evaluate(req) for c, req in requests.items()}
        if [decisions[str(c)]['decision'] for c in CONTEXTS] != ['within_observed_budget', 'over_budget']:
            raise ValueError('planner did not discriminate at the illustrative budget')
        file_only_within = raw['model_file_bytes'] <= budget * MIB
    else:
        budget, decisions, file_only_within, requests = None, None, None, {}
    return ({'scope': raw['scope'], 'model_file_bytes': raw['model_file_bytes'],
             'stats': stats, 'illustrative_process_budget_mib': budget,
             'same_file_bytes_fit_budget_for_both': file_only_within,
             'planner_reports': decisions}, requests)


def validate_output_paths(input_path, paths):
    """Reject aliases and nonregular entries before touching any derived output."""
    input_metadata = input_path.stat()
    for path in paths:
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError(f'unsafe output path: {path.name} must be a regular file with no other hard links')
        # A regular output may itself be the target of the input symlink.
        if os.path.samestat(input_metadata, metadata):
            raise ValueError(f'unsafe output path: {path.name} aliases raw evidence')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', type=Path, help='directory containing qwen-context-runs.json')
    root = parser.parse_args().results_dir
    input_path = root / 'qwen-context-runs.json'
    try:
        data = read_profile_bundle(input_path)
        if len(data) > MAX_INPUT_BYTES:
            raise ValueError(f'JSON exceeds maximum of {MAX_INPUT_BYTES} bytes')
        raw = json.loads(data.decode('utf-8'),
                         object_pairs_hook=unique_fields, parse_constant=no_nonfinite)
        report, requests = summarize(raw)
    except (ValueError, OSError, RecursionError) as exc:
        print(f'Invalid evidence: {exc}', file=sys.stderr)
        raise SystemExit(2)
    # These two files are derived outputs, not the raw measurement record.
    # A successful no-separation rerun must not leave earlier requests available.
    request_paths = {ctx: root / f'qwen-context-request-{ctx}.json' for ctx in CONTEXTS}
    report_path = root / 'qwen-context-report.json'
    try:
        validate_output_paths(input_path, [*request_paths.values(), report_path])
        for ctx, path in request_paths.items():
            if ctx in requests:
                path.write_text(json.dumps(requests[ctx], indent=2)+'\n')
            else:
                path.unlink(missing_ok=True)
        report_path.write_text(json.dumps(report, indent=2)+'\n')
    except (ValueError, OSError) as exc:
        print(f'Cannot write derived outputs: {exc}', file=sys.stderr)
        raise SystemExit(2)
