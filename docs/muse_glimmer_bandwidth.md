# Lossless INT4 projection experiments on M3 Ultra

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

### Matched byte-field and repacking test

D5-3 constructs a packed word directly from the tag planes and their
corrections. Four such words hold 32 codes. It never makes an intermediate
array of 32 integers. The test below isolates a different question. If
eight decoded codes already occupy eight bytes, how much time does it
take to pack them back into one word before the dot products?

```sh
make -j 4 mg-bandwidth-bench
./tests/test_mg_bitsplit
python3 -B -m unittest bench.tests.test_mg_bandwidth_bench
work=$(mktemp -d)
python3 -B tools/mg_bandwidth_bench.py synth --codec d5-bytes --out "$work/synth"
python3 -B tools/mg_bandwidth_bench.py synth --codec d5-bytes --validation api --out "$work/api"
python3 -B tools/mg_bandwidth_bench.py synth --codec d5-bytes --validation shader --out "$work/shader"
python3 -B tools/mg_bandwidth_bench.py check --codec d5-bytes --model "$MODEL" --layers all --out "$work/all"
python3 -B tools/mg_bandwidth_bench.py time --codec d5-bytes --model "$MODEL" --layers three --pairs 10 --out "$work/time"
```

The raw INT4 control and D5-3 stay in this sweep. D5-9 through D5-15
use the same compressed images and the same 62,664-byte table. Each
byte holds one code in the range 0–15. The direct paths position the
codes in the low bits of half values and compensate with the scale.
The repack paths form 32-bit words and use the ordinary nibble expansion.
D5-15 converts four unsigned bytes at a time directly to FP32. The
dequantizing FMA and the dot products use FP32 in every case.
D5-13 and D5-14 each hold four `uint2` values, or 32 bytes of codes.
Only the audit specialization writes reconstructed codes to a
device buffer.

| Codes decoded before the first dot | Direct | Repack |
|---:|---|---|
| 8 | D5-9 | D5-10 |
| 16 | D5-11 | D5-12 |
| 32 | D5-13 | D5-14 |

After the raw comparisons each process runs six additional blocks per
row of the table, alternating ABBA and BAAB. The first two blocks warm
up both variants. For each side, average its two observations per block
and take the median of the last four block averages. Each process
contributes one independent pair. In `report.json`, `matched` gives
the geometric mean and two-sided 95% bootstrap interval of repack time
divided by direct time. Above one favors the direct path. The separate
`variants` section compares each path with raw INT4.

The matched test includes the change in expansion instructions after
the repack. It cannot attribute the difference to a single instruction
or determine physical register use, spilling or occupancy.

On the M3 Ultra all 52 Down layers matched the raw codes, FP32
accumulators and BF16 outputs. The synthetic suite also passed with
API and Shader Validation enabled separately. Timings below use the
same three layers and ten processes as the D5 comparison above, with
validation off. Times are medians in microseconds per dispatch.

| Group | Direct GPU | Repack GPU | Repack / direct GPU (95% CI) | Direct faster |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 230.99 | 253.79 | 1.0985 (1.0981–1.0989) | 10/10 |
| 16 | 208.13 | 223.22 | 1.0723 (1.0718–1.0726) | 10/10 |
| 32 | 208.51 | 222.33 | 1.0661 (1.0658–1.0663) | 10/10 |

Skipping the repack saved time when starting from byte fields. In
the separate raw comparisons, the fastest direct byte route was D5-11
at 208.50 µs. D5-3 took 173.71 µs and its paired raw control took
105.30 µs. D5-3 already avoids the byte-to-nibble conversion. The
test adds no decoder or validation pass to inference.

## Four-code exception masks (G4)

The G4 test covers Down and fused Gate/Up with SwiGLU. A code keeps its
low two bits and its high bit. For codes 4 through 11 the missing bit is
the inverse of the high bit. Each group of four codes has one occupancy
bit. A set bit adds a four-bit correction mask to the side stream. The
decoder uses a SIMD prefix sum to find the masks for each lane. A shared
4 KiB constant buffer holds the lookup table for expanding the masks.

A tile contains 32 lanes of 32 codes. Down pairs adjacent rows. Gate/Up
pairs the same row of both matrices. Two tiles at a time share loads
and a prefix sum. A final half-width step exchanges data between the
two halves of a SIMD group. The original FP16 scales and offsets stay
in their own buffers. Each verified image includes 16 readable guard
bytes for unaligned side-stream loads.

Use the same machine, toolchain and local INT4 directory as above.
The runner exercises synthetic inputs under ordinary Metal, API
validation and shader validation. A run with a model also checks every
recovered weight word, the FP32 results and the BF16 outputs for the
selected layers before timing.

```sh
make mg-g4-bench
./tests/test_mg_g4
python3 -B -m unittest bench.tests.test_mg_g4_bench
work=$(mktemp -d)
python3 -B tools/mg_g4_bench.py --out "$work/synth"
python3 -B tools/mg_g4_bench.py --model "$MODEL" --layers 25 --pairs 1 --out "$work/probe"
python3 -B tools/mg_g4_bench.py --model "$MODEL" --layers three --pairs 10 --out "$work/three"
python3 -B tools/mg_g4_bench.py --model "$MODEL" --layers all --check-only --out "$work/check"
```

Use `--op down` or `--op gate` to select one operation. The Gate/Up
audit holds the original codes, a compressed copy and the full GPU
reconstruction at the same time. Each process builds its images in
memory and verifies them on the CPU at load time. Timed GPU kernels
reconstruct codes for the dot products with no weight audit or writeback.

Both BF16 references use the production Metal library. For FP32,
a separate instrumented copy of the production Down kernel records
the result before rounding. A separate Gate/Up kernel reproduces
the INT4 branch by hand and records both dot products, the SiLU
output and the final product. Recheck that copy when the production
branch changes. The host checks the entire BF16 output after each
command buffer, outside the timers. When an arm
repeats the same layer, only its last output remains. The runner matches
these outputs and input fingerprints to the independent audit process.

One pair is a smoke test. For timing use an even number of at least ten
processes per operation. Each process runs a first pair, five warmup
pairs and one measured pair. The runner reverses the order across
processes. The reported microseconds are batch times divided by dispatch
count. The runner rejects missing or unordered GPU timestamps and GPU
times exceeding the enclosing wall time by more than 1 µs per command
buffer. A one-sided 95% upper bound below one for the paired G4/raw
time ratios on both clocks qualifies rotating layers for further testing.
Full generation speed and physical register allocation require separate
measurements.

### M3 Ultra G4 result

An independent check over all 52 INT4 layers matched every reconstructed
code and the FP32 and BF16 reference arrays on the seeded activations.
The byte counts include scales, offsets and G4 guard regions. The common
4 KiB lookup table and copies of the original weights are excluded.

| Projection | Codes checked | FP32 values | BF16 values | Raw bytes | G4 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 6,911,164,416 | 346,112 | 346,112 | 3,563,569,152 | 3,337,599,616 |
| Gate/Up | 13,822,328,832 | 4,153,344 | 1,038,336 | 7,127,138,304 | 6,689,752,144 |

For each projection, ten fresh processes on the 80-core M3 Ultra visited
layers 0, 25 and 51 six times per command. Values below are warm medians
in microseconds per dispatch. The last column gives the geometric mean
of the paired GPU speed ratios with a two-sided 95% bootstrap interval.

| Projection | Raw GPU | G4 GPU | Raw wall | G4 wall | Raw GPU time / G4 GPU time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 105.29 | 101.32 | 118.00 | 113.99 | 1.039 [1.037, 1.041] |
| Gate/Up | 198.19 | 191.48 | 210.79 | 204.01 | 1.035 [1.033, 1.037] |

The first pair went the other way on the GPU. Down took 112.97 µs
with raw weights and 136.29 µs with G4. Gate/Up took 205.10 µs and
220.23 µs respectively. The two clocks cover individual command buffers
and exclude packing, input checks and process startup. These measurements
support a separate application trial. They do not establish an improvement
in request time. The application still uses its original weights.
