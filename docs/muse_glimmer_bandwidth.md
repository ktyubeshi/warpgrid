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

## What the Huffman benchmark times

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

## Reproduce the BitSplit D5 comparison

The same harness can isolate when reconstructed codes enter the dot
product. Build with `make mg-bandwidth-bench` and use a fresh directory
outside the repository. A timing run includes the synthetic and real
checks on its selected layers. Run the validation layers separately.

```sh
./tests/test_mg_bitsplit
work=$(mktemp -d)
python3 -B tools/mg_bandwidth_bench.py synth --codec d5 --out "$work/api" --validation api
python3 -B tools/mg_bandwidth_bench.py synth --codec d5 --out "$work/shader" --validation shader
python3 -B tools/mg_bandwidth_bench.py check --codec d5 --model "$MODEL" --layers all --out "$work/all"
python3 -B tools/mg_bandwidth_bench.py time --codec d5 --model "$MODEL" --layers three --pairs 10 --out "$work/time"
```

Each process builds the D5 representation in memory once per layer.
The host decoder checks every code against the original INT4 weights at
that point. The 16-byte guard lets a read cross the end of the last
variable-length tile. The audit changes the guard bytes and checks every
reconstructed word and every output bit. The timed kernels only write
BF16 results. After each timed interval the host checks the last BF16
output of every layer. Earlier repetitions in that command buffer share
the same output storage. D5 has no persistent cache and rejects `--cache`.

Each tile contains four groups of 256 codes in two rows. A group's
rounded mean is its center. D5 ranks the signed distances modulo 16 and
stores three bit planes. Five common distances have a complete code in
those planes. Other distances need one or three more bits. A tile whose
bit stream would exceed 512 bytes retains its original INT4 data. A
SIMD group uses the short path when every lane needs at most ten of the
three-bit fields. The 110 synthetic cases cover the 10/11 boundary,
raw and mixed tiles, all constant codes and the final half iteration.

| Route | Values consumed per step | Exchange between lanes |
| --- | --- | --- |
| D5-1 | Form a `uint4` containing 32 codes per lane per tile | Packed weights |
| D5-2 | Form one 8-code word and accumulate immediately | Packed word |
| D5-3 | Form a `uint4` and consume its four words | Final partial sums |
| D5-4 | Decode and consume one word at a time | Final partial sums |
| D5-5 | Select raw, short or long once before the word loop | Final partial sums |
| D5-6 | Convert four signed deltas at a time to codes and then FP32 | Final partial sums |
| D5-7 | Apply the center to the offset after wrap correction | Final partial sums |
| D5-8 | Use the code as a half subnormal and scale by 2^24 | Final partial sums |

Routes 6–8 skip nibble reassembly in timed compressed tiles. They use
a different lookup table, so a timing difference also includes lookup
costs. For center `c` and decoded delta `d`, route 7 computes
`q = (c + d) & 15` and uses `q - c` in the FMA. Using `d` unchanged
would be wrong at a wrap. Floating-point equivalence of the reassociation
is checked for the chosen inputs and coefficients. No general numerical
guarantee follows from this experiment.

The Metal source contains no 32-element byte or integer array for a
lane's weights. Keeping fewer values live in source code does not establish
physical register counts, spill traffic or effective GPU occupancy.
Those measurements require a separate profiling run.

### M3 Ultra result

The full 52-layer check matched 6,911,164,416 codes and the FP32 and
BF16 results for the seeded activations on all eight routes. The host
classified 6,674,362 of 6,749,184 tiles as short and 74,822 as wide based
on the encoded bit counts. None needed a raw fallback in this checkpoint. Counting scale and offset storage, the
image shrank from 3,563,569,152 to 3,230,878,720 bytes, a 9.34% reduction.
This excludes shared lookup tables and the original weights retained
for comparison.

A timing run on an 80-core M3 Ultra used ten fresh processes. Each
measured all eight routes, pairing each one with its own raw control.
For each arm the GPU visited layers 0, 25 and 51 six times. Times are
medians across processes in microseconds per layer, after dividing each
command buffer duration by 18. The fastest candidate, D5-3, took
1.66 times the raw GPU time. The 95% paired interval for raw time divided
by D5-3 time was 0.600–0.604. An earlier standalone implementation of
the late exchange took 169.6 µs. Both failed the performance screen.

| Route | Paired raw GPU | D5 GPU | D5 host through completion |
| --- | ---: | ---: | ---: |
| D5-1 | 104.54 | 175.60 | 187.98 |
| D5-2 | 104.68 | 230.42 | 242.80 |
| D5-3 | 104.48 | 173.81 | 186.69 |
| D5-4 | 104.33 | 216.26 | 228.68 |
| D5-5 | 104.38 | 197.56 | 210.02 |
| D5-6 | 104.53 | 293.30 | 306.08 |
| D5-7 | 104.44 | 300.81 | 313.35 |
| D5-8 | 104.42 | 271.48 | 283.54 |

These results cover one projection in a controlled loop. They do not
measure full generation, prefill or speculative verification.
