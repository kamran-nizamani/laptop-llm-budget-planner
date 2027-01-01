"""Offline CPU-only LLM memory budget screening, not a runtime benchmark."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

MIB = 1 << 20
MIN_SAMPLES = 20
MAX_INPUT_BYTES = 1_000_000
MAX_RAM_MIB = 1_048_576
KEY_FIELDS = {
    'cpu', 'os', 'runtime', 'model_revision', 'artifact_sha256', 'threads',
    'prompt_tokens', 'output_tokens', 'context_tokens', 'batch_tokens',
    'workload_id', 'state', 'cache_dtype',
}


def as_object(value, required, where, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f'{where} must be an object')
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f'{where} missing={sorted(missing)} extra={sorted(extra)}')
    return value


def number(value, where, lower=1, upper=1 << 50):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f'{where} must be an integer between {lower} and {upper}')
    return value


def label(value, where):
    if not isinstance(value, str) or not 1 <= len(value) <= 200 or not value.strip():
        raise ValueError(f'{where} must be a nonblank string of at most 200 characters')
    return value


def checked_key(key):
    as_object(key, KEY_FIELDS, 'workload')
    for field in {'threads', 'output_tokens', 'context_tokens', 'batch_tokens'}:
        number(key[field], field, upper=1_000_000)
    number(key['prompt_tokens'], 'prompt_tokens', 0, 1_000_000)
    for field in KEY_FIELDS - {
        'threads', 'output_tokens', 'context_tokens', 'batch_tokens', 'prompt_tokens'
    }:
        label(key[field], field)
    sha = key['artifact_sha256']
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('artifact_sha256 must be a lowercase SHA-256 hex digest')
    if key['state'] not in {'cold', 'warm'}:
        raise ValueError('state must be cold or warm')
    if key['cache_dtype'] not in {'f32', 'f16', 'bf16'}:
        raise ValueError('cache_dtype must be f32, f16, or bf16')
    if key['batch_tokens'] > key['context_tokens']:
        raise ValueError('batch_tokens exceeds context_tokens')
    return tuple(key[field] for field in sorted(KEY_FIELDS))


def config_estimate(model, workload):
    as_object(model, {'revision', 'layers', 'key_value_heads', 'head_dim',
                      'model_context_tokens', 'source'}, 'model')
    label(model['source'], 'model.source')
    if label(model['revision'], 'model.revision') != workload['model_revision']:
        raise ValueError('model.revision differs from workload.model_revision')
    for field in ('layers', 'key_value_heads', 'head_dim'):
        number(model[field], f'model.{field}', upper=1024)
    number(model['model_context_tokens'], 'model.model_context_tokens', upper=1_000_000)
    dtype_size = {'f32': 4, 'f16': 2, 'bf16': 2}[workload['cache_dtype']]
    return (2 * dtype_size * model['layers'] * model['key_value_heads']
            * model['head_dim'] * workload['context_tokens'])


def percentile95(values):
    ordered = sorted(values)
    rank = (95 * len(ordered) + 99) // 100
    return ordered[rank - 1]


def verified_profiles(profiles):
    if not isinstance(profiles, list):
        raise ValueError('profiles must be a list')
    by_key = {}
    for profile in profiles:
        as_object(profile, {'workload', 'provenance', 'source', 'runs'}, 'profile')
        key = checked_key(profile['workload'])
        if key in by_key:
            raise ValueError('duplicate profile workload')
        if profile['provenance'] not in ('measured', 'synthetic'):
            raise ValueError('provenance must be measured or synthetic')
        label(profile['source'], 'profile.source')
        runs = profile['runs']
        if not isinstance(runs, list) or not 1 <= len(runs) <= 1000:
            raise ValueError('runs must be a list with 1 to 1000 records')
        for run in runs:
            if isinstance(run, dict) and 'failure' in run:
                as_object(run, {'failure'}, 'failed run')
                if run['failure'] not in ('oom', 'timeout', 'runtime_error'):
                    raise ValueError('invalid run failure')
            else:
                as_object(run, {'peak_rss_bytes', 'ttft_ms'}, 'run')
                number(run['peak_rss_bytes'], 'peak_rss_bytes')
                number(run['ttft_ms'], 'ttft_ms', lower=0)
        by_key[key] = profile
    return by_key


def evaluate(request):
    as_object(request, {'model', 'workload', 'budget', 'profiles'}, 'request')
    workload = request['workload']
    key = checked_key(workload)
    model = request['model']
    estimate = config_estimate(model, workload)
    budget = as_object(request['budget'], {'ram_mib', 'reserve_mib', 'max_ttft_ms'}, 'budget')
    ram = number(budget['ram_mib'], 'ram_mib', upper=MAX_RAM_MIB)
    reserve = number(budget['reserve_mib'], 'reserve_mib', lower=0, upper=ram - 1)
    ttft_budget = number(budget['max_ttft_ms'], 'max_ttft_ms')
    profiles = verified_profiles(request['profiles'])
    available = (ram - reserve) * MIB
    report = {
        'decision': 'not_verified',
        'reasons': [],
        'available_ram_bytes': available,
        'dense_kv_bytes_estimate': estimate,
        'model_config_source': model['source'],
        'max_ttft_ms': ttft_budget,
        'profile': None,
    }
    if workload['context_tokens'] > model['model_context_tokens']:
        report.update(decision='over_budget', reasons=['context_above_model_limit'])
        return report
    if workload['prompt_tokens'] + workload['output_tokens'] > workload['context_tokens']:
        report.update(decision='over_budget', reasons=['prompt_and_output_above_context'])
        return report

    profile = profiles.get(key)
    if profile is None:
        report['reasons'] = ['no_exact_profile']
        return report

    runs = profile['runs']
    successes = [r for r in runs if 'failure' not in r]
    failures = sorted({r['failure'] for r in runs if 'failure' in r})
    rss = max((r['peak_rss_bytes'] for r in successes), default=None)
    p95 = percentile95([r['ttft_ms'] for r in successes]) if successes else None
    report['profile'] = {
        'provenance': profile['provenance'],
        'source': profile['source'],
        'runs': len(runs),
        'max_observed_peak_rss_bytes': rss,
        'observed_nearest_rank_p95_ttft_ms': p95,
        'observed_rss_headroom_bytes': available - rss if rss is not None else None,
        'successful_runs': len(successes),
        'failed_runs': len(runs) - len(successes),
        'failure_types': failures,
    }
    if profile['provenance'] != 'measured':
        report['reasons'] = ['synthetic_profile']
        return report

    violations = []
    if rss is not None and rss > available:
        violations.append('observed_peak_rss_above_ram_budget')
    if p95 is not None and p95 > ttft_budget:
        violations.append('observed_p95_ttft_above_latency_budget')
    if violations:
        report.update(decision='over_budget', reasons=violations)
    elif failures:
        report['reasons'] = ['failed_measured_runs']
    elif len(runs) < MIN_SAMPLES:
        report['reasons'] = ['insufficient_measured_runs']
    else:
        report.update(decision='within_observed_budget', reasons=['exact_measured_profile'])
    return report


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON field: {key}')
        result[key] = value
    return result


def no_nonfinite(token):
    raise ValueError(f'non-finite number: {token}')


def read_profile_bundle(path):
    # The CLI consumes a finite JSON file, not a pipe or device stream.
    # Check before opening for portability and check the opened descriptor
    # again in case the path was replaced. Nonblocking open prevents a FIFO
    # substituted between the checks from waiting for a writer on POSIX.
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('profile bundle must be a regular file')
    flags = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('profile bundle must be a regular file')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            return stream.read(MAX_INPUT_BYTES + 1)
    finally:
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile_bundle', type=Path, help='JSON request; see examples/')
    args = parser.parse_args(argv)
    try:
        raw = read_profile_bundle(args.profile_bundle)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError('JSON exceeds maximum of 1000000 bytes')
        request = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_fields,
                             parse_constant=no_nonfinite)
        report = evaluate(request)
    except (ValueError, OSError, RecursionError) as exc:
        print(f'Invalid input: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return {'within_observed_budget': 0, 'over_budget': 1, 'not_verified': 3}[report['decision']]


if __name__ == '__main__':
    raise SystemExit(main())
