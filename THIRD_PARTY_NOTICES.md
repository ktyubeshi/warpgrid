# Third-Party Notices

WarpGrid is licensed under the [Apache License 2.0](LICENSE).

The following files incorporate code adapted from third-party open-source projects under their own licenses:

| Upstream Project & Version | Upstream File (SHA-256) | Local File | Usage & Modifications | License |
|---|---|---|---|---|
| [Niko1221/Strata v0.2.38](https://github.com/Niko1221/Strata/blob/91eb3c22e7e3986030e2304a5d6c77d7672c3494/engine/src/glimmer/glimmer_suffix.hpp) (`91eb3c22e7e3986030e2304a5d6c77d7672c3494`) | `engine/src/glimmer/glimmer_suffix.hpp` (`025ed28905873f3b50258f6fbe112098c20e05799af5be2ec44378b48caa974c`) | `src/models/muse_glimmer/suffix_drafter.hpp` | Partial port of `SuffixDrafter` (dual-table 4-gram prompt + 4-gram/3-gram generated index, scan cap 16, continuation cursor, miss cooldown). Adapted for WarpGrid: anchor-before-history adapter, bounded per-slot entry cap/eviction counters, snapshot/restore, and route telemetry. Upstream `exp_race_*` helpers are omitted. | [LICENSES/Strata-MIT.txt](LICENSES/Strata-MIT.txt) |
| [Niko1221/Strata v0.2.38](https://github.com/Niko1221/Strata/blob/91eb3c22e7e3986030e2304a5d6c77d7672c3494/engine/src/glimmer/glimmer_suffix.hpp) (`91eb3c22e7e3986030e2304a5d6c77d7672c3494`) | `engine/src/glimmer/glimmer_suffix.hpp` (`025ed28905873f3b50258f6fbe112098c20e05799af5be2ec44378b48caa974c`) | `tests/test_host.cpp` (test-only `strata_ref_w8` namespace) | Minimal reference copy of `SuffixDrafter` matching v0.2.38 lookup semantics for round-by-round differential parity testing. | [LICENSES/Strata-MIT.txt](LICENSES/Strata-MIT.txt) |
