"""Real Tracr compilation and forward-pass smoke test, based on its upstream reverse example.

No mocks or fallback: import, compile or inference failures are real failures.
"""
import itertools
import json
from importlib.metadata import version
from pathlib import Path
import time


def main():
    import numpy as np
    from tracr.rasp import rasp
    from tracr.compiler import compiling

    bos = 'BOS'
    vocab = {1, 2, 3}
    length = rasp.SelectorWidth(rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.TRUE))
    target = length - rasp.indices - 1
    program = rasp.Aggregate(rasp.Select(rasp.indices, target, rasp.Comparison.EQ), rasp.tokens)
    start = time.perf_counter()
    model = compiling.compile_rasp_to_model(program, vocab=vocab, max_seq_len=5, compiler_bos=bos)
    compile_seconds = time.perf_counter() - start
    # Exhaust all sequences of lengths 1–3, plus several maximum-length examples.
    cases = [list(x) for n in (1, 2, 3) for x in itertools.product(sorted(vocab), repeat=n)]
    cases += [[1,2,3,2,1], [1,1,2,3,3], [3,3,3,3,3], [3,1,1,2]]
    for x in cases:
        expected = x[::-1]
        interpreted = list(program(x))
        actual = list(model.apply([bos, *x]).decoded)
        if interpreted != expected or actual != [bos, *expected]:
            raise AssertionError(f'Input {x}: reference {expected}, RASP {interpreted}, transformer {actual}')
    arrays = [np.asarray(a) for module in model.params.values() for a in module.values()]
    result = {'experiment': 'reverse', 'cases_passed': len(cases), 'cases_total': len(cases),
              'vocab': sorted(vocab), 'max_seq_len': 5, 'causal': False,
              'compile_seconds': compile_seconds, 'parameter_count': sum(int(a.size) for a in arrays),
              'parameter_bytes_uncompressed': sum(int(a.nbytes) for a in arrays),
              'parameter_shapes': [list(a.shape) for a in arrays],
              'versions': {p: version(p) for p in ('tracr','jax','jaxlib','dm-haiku','numpy')}}
    print(json.dumps(result, indent=2))
    # Optional explicit evidence file; normal CI does not alter tracked files.
    import sys
    if len(sys.argv) == 2:
        path = Path(sys.argv[1]); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__': main()
