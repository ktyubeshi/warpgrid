# Lossless INT4 Down experiments on M3 Ultra

The question is whether reading fewer bytes pays for the extra work of
decoding them during a single-row projection. This benchmark keeps the
shipping kernels and model loader unchanged. The compressed paths live
in a separate test executable and Metal library. There is no runtime
switch, disk format for inference, or change to the server.

## Reproduce the Huffman comparison

Use an Apple M3 Ultra with the Metal 4 command line tools. The host codec
test also builds separately with `make tests/test_weight_codec`. The
benchmark requires a local Muse Glimmer 1.5 30B INT4 safetensors directory
with 52 layers. Each Down weight has 6,656 rows of 19,968 four-bit codes.
Each group of 256 codes carries an FP16 scale and FP16 offset. Activations
are seeded BF16 values, so a run does not require prompts or an assistant.
Allow space for both derived layouts, several GB for all 52 layers.

```sh
make mg-bandwidth-bench
./tests/test_weight_codec
python3 -B -m unittest bench.tests.test_mg_bandwidth_bench
work=$(mktemp -d)
python3 -B tools/mg_bandwidth_bench.py synth --out "$work/synth" --validation api
python3 -B tools/mg_bandwidth_bench.py synth --out "$work/shader" --validation shader
python3 -B tools/mg_bandwidth_bench.py check --model "$MODEL" --layers 25 --out "$work/check"
python3 -B tools/mg_bandwidth_bench.py time --model "$MODEL" --layers three --pairs 10 --out "$work/time"
```

Run one job at a time. Set `MODEL` to the local directory and use a fresh
output path outside any checkout. Keep the whole work directory private.
It contains command lines, local paths, fingerprints and process records.
The runner normally removes derived weights before returning. A forced
stop can leave weight files behind. An optional separate `--cache` directory
(mode 0700) retains the derived weights for subsequent local runs. The
loader checks their metadata, integrity and full byte recovery against
the original model.

## What is timed

The input layout uses two rows by 512 columns per tile. The CPU encodes
64- and 256-symbol streams, storing the original nibbles for streams that
do not benefit from coding. The shader can use device reads or stage data
in threadgroup memory. The lookup table can live in constant or threadgroup
memory. All variants keep the scale and offset values.

* **A** runs the existing INT4 function from the application library.
* **B** measures the cost of indexed raw tiles with the same arithmetic.
* **C** expands streams and checks a checksum. It omits the projection.
* **D** decodes 64-symbol streams and computes the projection in the
  same dispatch, using either 8- or 10-bit lookahead.

A real run first checks 76 synthetic cases. The model audit checks all
recovered bytes and the FP32 and BF16 output bits where applicable. The
FP32 reference is a generated copy of the raw kernel with a tap before
the BF16 cast. Timing uses separate specializations without those writes.
Each timed process checks its own BF16 baseline against the earlier audit.
Invalid, incomplete or inconsistent logs stop the run. A failed run has
no eligible timing result.

`--layers 25` repeats one layer 16 times. `three` rotates layers 0, 25
and 51 six times. `all` visits the 52 layers once. Each arm submits one
command buffer and waits once. The host clock includes encoding, submission
and waiting. The GPU clock covers the command buffer. The report divides
each duration by its dispatch count. Packing, restoration and validation
are outside the measured interval.

Each new process measures 34 comparisons to A after two warm pairs per
comparison. The arm order alternates across processes. Use an even count
of at least ten. In `report.json`, `raw_over_variant` gives the geometric
mean of paired speedups and the endpoints of a 95% bootstrap interval.
Only a rotating, balanced D run can pass the initial screen. Its one-sided
upper bound on the candidate/raw time ratio must be below one on both
the GPU and host clocks. These intervals are per comparison. A promising
result needs independent confirmation on another input and a separate
end-to-end benchmark before any inference change.
