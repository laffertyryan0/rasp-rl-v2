"""Real Tracr causal compilation and forward-pass smoke tests.

Compiles two causal programs with ``causal=True`` and checks the actual
transformers against independent Python references on exhaustive short
sequences:

* ``lib.shift_by(1, tokens)``: position i copies token i-1. Tracr's
  ``default=None`` means "leave the residual unchanged", so the first
  (no-predecessor) position is deliberately not asserted.
* ``lib.make_frac_prevs(tokens == target)``: position i is the fraction of
  tokens up to and including i equal to ``target``; every position is checked.

Both are also checked for future-token independence by comparing full-sequence
outputs with outputs for a shorter prefix. No mocks or fallback: import,
compile or inference failures are real failures.
"""
import itertools
import json
import math
from importlib.metadata import version
from pathlib import Path
import sys
import time


def reference_previous_token(x):
    """Independent causal reference: position i sees x[i-1], else None."""
    return [None, *x[:-1]]


def reference_fraction_so_far(x, target):
    """Independent causal reference: fraction of tokens <= i equal to target."""
    result = []
    count = 0
    for i, token in enumerate(x, 1):
        count += token == target
        result.append(count / i)
    return result


def exhaustive_cases(vocab, max_len):
    cases = [list(x) for n in range(1, max_len) for x in itertools.product(sorted(vocab), repeat=n)]
    cases += [list(x) for x in itertools.product(sorted(vocab), repeat=max_len)][:12]
    return cases


def check_prefix_consistency(model, bos, x, decoded, atol=0.0):
    """A proper prefix must produce identical outputs for shared positions."""
    if len(x) < 2:
        return 0
    prefix = x[:-1]
    prefix_decoded = list(model.apply([bos, *prefix]).decoded)
    full_prefix = decoded[:len(prefix_decoded)]
    if len(prefix_decoded) != len(full_prefix):
        ok = False
    else:
        ok = all(
            a == b if isinstance(a, str) or isinstance(b, str)
            else math.isclose(a, b, rel_tol=1e-6, abs_tol=atol)
            for a, b in zip(prefix_decoded, full_prefix))
    if not ok:
        raise AssertionError(
            f'Input {x}: prefix {prefix} outputs {prefix_decoded} '
            f'differ from full-sequence prefix {full_prefix}')
    return 1


def run_previous_token(bos, vocab, max_seq_len):
    from tracr.compiler import compiling, lib
    from tracr.rasp import rasp

    program = lib.shift_by(1, rasp.tokens)
    start = time.perf_counter()
    model = compiling.compile_rasp_to_model(
        program, vocab=vocab, max_seq_len=max_seq_len, causal=True,
        compiler_bos=bos)
    compile_seconds = time.perf_counter() - start

    cases = exhaustive_cases(vocab, max_seq_len)
    prefix_checks = 0
    none_position_outputs = set()
    inference_start = time.perf_counter()
    for x in cases:
        expected = reference_previous_token(x)
        interpreted = list(program(x))
        if interpreted != expected:
            raise AssertionError(f'Input {x}: reference {expected}, RASP {interpreted}')
        decoded = list(model.apply([bos, *x]).decoded)
        if decoded[0] != bos:
            raise AssertionError(f'Input {x}: BOS slot decoded as {decoded[0]!r}')
        actual = decoded[1:]
        for position, (want, got) in enumerate(zip(expected, actual)):
            if want is None:
                none_position_outputs.add(got)
                continue
            if got != want:
                raise AssertionError(
                    f'Input {x} position {position}: reference {want}, transformer {got}')
        prefix_checks += check_prefix_consistency(model, bos, x, decoded)
    inference_seconds = time.perf_counter() - inference_start

    return model, {
        'experiment': 'previous_token',
        'program': 'tracr.compiler.lib.shift_by(1, rasp.tokens)',
        'description': 'Output position i copies input token i-1; '
                       'the no-predecessor position uses Tracr default=None and is not asserted.',
        'cases_passed': len(cases),
        'cases_total': len(cases),
        'causal_prefix_checks_passed': prefix_checks,
        'observed_none_position_outputs': sorted(none_position_outputs, key=repr),
        'vocab': sorted(vocab),
        'max_seq_len': max_seq_len,
        'causal': True,
        'compile_seconds': compile_seconds,
        'inference_seconds_total': inference_seconds,
    }


def run_fraction_so_far(bos, vocab, max_seq_len, target=1):
    from tracr.compiler import compiling, lib
    from tracr.rasp import rasp

    program = lib.make_frac_prevs(rasp.tokens == target)
    start = time.perf_counter()
    model = compiling.compile_rasp_to_model(
        program, vocab=vocab, max_seq_len=max_seq_len, causal=True,
        compiler_bos=bos)
    compile_seconds = time.perf_counter() - start

    cases = exhaustive_cases(vocab, max_seq_len)
    prefix_checks = 0
    inference_start = time.perf_counter()
    for x in cases:
        expected = reference_fraction_so_far(x, target)
        interpreted = list(program(x))
        if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                   for a, b in zip(interpreted, expected)):
            raise AssertionError(f'Input {x}: reference {expected}, RASP {interpreted}')
        decoded = list(model.apply([bos, *x]).decoded)
        if decoded[0] != bos:
            raise AssertionError(f'Input {x}: BOS slot decoded as {decoded[0]!r}')
        actual = decoded[1:]
        for position, (want, got) in enumerate(zip(expected, actual)):
            if not math.isclose(got, want, rel_tol=1e-5, abs_tol=1e-6):
                raise AssertionError(
                    f'Input {x} position {position}: reference {want}, transformer {got}')
        prefix_checks += check_prefix_consistency(model, bos, x, decoded, atol=1e-6)
    inference_seconds = time.perf_counter() - inference_start

    return model, {
        'experiment': 'fraction_so_far',
        'program': f'tracr.compiler.lib.make_frac_prevs(rasp.tokens == {target})',
        'description': 'Output position i is the fraction of tokens up to and '
                       'including i equal to the target; all positions asserted.',
        'target': target,
        'cases_passed': len(cases),
        'cases_total': len(cases),
        'causal_prefix_checks_passed': prefix_checks,
        'vocab': sorted(vocab),
        'max_seq_len': max_seq_len,
        'causal': True,
        'compile_seconds': compile_seconds,
        'inference_seconds_total': inference_seconds,
    }


def main():
    import numpy as np

    bos = 'BOS'
    vocab = {1, 2, 3}
    max_seq_len = 5
    experiments = []
    models = []
    for run in (run_previous_token, run_fraction_so_far):
        model, result = run(bos, vocab, max_seq_len)
        models.append(model)
        experiments.append(result)

    # Report parameter counts for each compiled model separately.
    for model, result in zip(models, experiments):
        arrays = [np.asarray(a) for module in model.params.values() for a in module.values()]
        result['parameter_count'] = sum(int(a.size) for a in arrays)
        result['parameter_bytes_uncompressed'] = sum(int(a.nbytes) for a in arrays)
        result['versions'] = {
            p: version(p) for p in ('tracr', 'jax', 'jaxlib', 'dm-haiku', 'numpy')}

    output = {'experiments': experiments}
    print(json.dumps(output, indent=2))
    # Optional explicit evidence file; normal CI does not alter tracked files.
    if len(sys.argv) == 2:
        path = Path(sys.argv[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()