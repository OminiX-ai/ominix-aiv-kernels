# Paired Ascend 910B kernel measurements

The [910B1](910b1.csv) and [910B2](910b2.csv) files compare the same C entry points on one device at a time. Both chips used CANN 9.3, device 6, and aarch64 hosts. The original shared ELF at `1b762bf` has SHA-256 `e98900bafcf1638604c089d70ea9effa27943d244ae667270cbb98ea70309ac0`. The new ELF has SHA-256 `be5411fd9fdaacab8601fa4dca49deda7318932ae1242c675e882d6d213b4914`. Both independent builds and the byte array in the C header matched.

## Selected results

Each cell gives the baseline and new median microseconds per call, followed by their ratio. Width refers to the tensor dimension in the test. The cases use representative model shapes. Actual generation also depends on other operators, communication, memory and sampling.

| Case | Rows × width | B1 µs | B2 µs |
|---|---:|---:|---:|
| `ds_clipped` | 1 × 2304 | 2.60 → 2.43 (1.07×) | 3.85 → 3.35 (1.15×) |
| `ds_clipped` | 6 × 2304 | 10.01 → 2.74 (3.66×) | 10.27 → 2.86 (3.59×) |
| `ds_argmax` | 6 × 32320 | 6.65 → 4.86 (1.37×) | 6.88 → 5.14 (1.34×) |
| `glm_dense` | 4 × 1536 | 5.89 → 2.37 (2.48×) | 6.09 → 3.83 (1.59×) |
| `glm_expert` | 1 × 2048 | 2.20 → 2.22 (0.99×) | 3.56 → 3.56 (1.00×) |
| `asr_tts_swi` | 14 × 6144 | 20.45 → 3.97 (5.16×) | 20.94 → 4.02 (5.21×) |
| `asr_tts_norm` | 8 × 2048 | 15.63 → 3.48 (4.49×) | 15.97 → 3.86 (4.13×) |
| `image_sp8_qkv` | 512 × 4096 | 65.50 → 35.58 (1.84×) | 49.92 → 18.97 (2.63×) |
| `h3_adaln_bf16` | 512 × 5376 | 68.32 → 46.29 (1.48×) | 62.85 → 44.64 (1.41×) |
| `mistral_conv` | 512 × 3520 | 314.85 → 43.98 (7.16×) | 319.90 → 45.62 (7.01×) |

Both chips passed the 28 reference cases. The extended comparison covered 511,357,554 bytes over 155 cases on each chip, with zero mismatches against the indicated references. Among the 150 timed cases, 147 had lower medians on B1 and 144 on B2. The slowest relative results were 0.987× and 0.978×, respectively. Near-equal timings vary across runs, particularly for a single row.

## Reproduction

Use a baseline source tree including its original artifacts. From this checkout, after sourcing CANN, run `scripts/compare_aiv.sh ../baseline 6 17 all > paired.csv`. The script checks both embedded images, builds temporary C runtimes and test programs, runs the 28 reference tests and sends CSV to stdout. The script leaves both source trees intact. To test a freshly built ELF, run `scripts/build_elf.sh` in a disposable checkout first.

Each side uses the same device and stream, with five warm-up launches. The harness alternates which side runs first over 17 trials, synchronizes the stream, and divides elapsed wall time by launches per trial. The CSV includes the launch count and the ratio of medians. In/out buffers start each batch from identical values. Timed repetitions can update recurrent state. A second correctness pass swaps output poison values and checks 64-byte guards.

## Correctness controls

- Five rows have zero timing trials. The BF16 clipping case uses a host-clipped reference for the up projection. Four narrow normalization cases use a synchronized reference with zero shift and scale. The candidate disables modulation as requested by its flags.
- Independent checks also cover positive and negative clipping, scale writes, INT8 tails, and argmax when every score is negative infinity. These do not contribute timing rows. Using the original runtime for both sides fails each of the `tails`, `clip`, `negative` and `identity` groups.
- For convolution the recurrent state is checked with separate and aliased input/output, partial channels and partial time tiles. For Ulysses the checks include partial sequences, padding and wire-format scales. Cache, residual and scale writes count toward the byte totals.

## B2 Euler step and loader recheck

The [Euler comparisons](910b2_euler.csv) run three inputs at each of 61
lengths per precision. The older 4096-element path modified guard elements
in 46 FP16 and 43 FP32 lengths. The new 8192-element double buffer uses
exact byte lengths for the last DMA. All active bytes matched the CPU
calculation and every guard remained intact. On 14 timed shapes the median
speed ratios against the previous release were 1.0353 for FP16 and
1.0049 for FP32. These ratios exclude decoder and file I/O.

The [release comparison](910b2_release.csv) covers 155 calls against the
previous ELF on B2 with zero changed bytes. The 28 numerical reference tests
also passed. The CPU executable ominix_aiv_test_device_cache checks parallel
registration, failed lookups, explicit and implicit device IDs and retries.
Enable OMINIX_AIV_BUILD_TESTS in CMake to build both checks.
