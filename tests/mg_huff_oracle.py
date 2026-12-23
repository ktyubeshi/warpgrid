"""Make a test-only copy of the raw PSO with a tap before BF16 rounding."""
from pathlib import Path
import sys


def emit(source):
    marker = 'kernel void mg_nvfp4_gemv_t1('
    if source.count(marker) != 1:
        raise ValueError('raw GEMV entry point changed')
    start = source.index(marker)
    body = source[start:source.index('\n}', start)+2]
    body = body.replace(marker, 'kernel void mg_huff_raw_fp32(\n    device float* trace [[buffer(5)]],')
    for r in ('0', '1'):
        raw = f'if (lane == 0u) y[row{r}] = bfloat(sum{r});'
        if body.count(raw) != 1:
            raise ValueError('raw GEMV store changed')
        body = body.replace(raw, f'if (lane == 0u) trace[row{r}] = sum{r};\n        ' + raw)
    return body + '\n'


if __name__ == '__main__':
    sys.stdout.write(emit(Path(sys.argv[1]).read_text()))
