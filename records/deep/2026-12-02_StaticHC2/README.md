# Track 1 `deep`: static 2-stream hyper-connections (StaticHC2)

Hyper-connections reduced to their static part, with two residual streams, written so that whole-model
`torch.compile` fuses the connection into the sublayers.

- **Residual:** [`residual.py`](residual.py), no fast model
- **Steps / lr:** `--steps 2500 --lr 0.02` (routing scalars: AdamW lr 1e-3, no weight decay)
- **Time:** 512.6 s mean `train_time` (512.09–513.19 s), on 8× H100 SXM
- **Val loss:** 3.33249 mean over 5 seeds (sd 0.00245); every seed is below the target
- **Target:** 3.336. One-sided t-test, n = 5: t = −3.20, df = 4, **p ≈ 0.017**. This is above the rules' p < 0.01;
  the seed-to-seed spread here is about 4× Pre-LN's (0.00065), so it would take ~10 seeds to show p < 0.01 at this mean.
- **Stack:** torch 2.11 (`requirements.txt`) with `--compile model`

```bash
./run.sh --track deep --residual records/deep/2026-12-02_StaticHC2/residual.py --steps 2500 --lr 0.02 --seed S \
    --val-every 250 --compile model
```

`--compile` and `--val-every` change only execution and logging, not the math.

## The residual

Two streams `a`, `b` start as copies of the embedding. Each sublayer `i` has six learned scalars:
a read `pre_i` (2), a stream-mixing matrix `A_i` (2 × 2, `A[source, destination]`) and a write `post_i` (2):

    u = F_i(LN_i(pre_a a + pre_b b))
    a <- A_aa a + A_ba b + post_a u
    b <- A_ab a + A_bb b + post_b u

and the head reads `a + b`. Init is the HC one: sublayer `i` reads stream `i % 2`, `A = I`, `post = 1`.
That adds 6 scalars per sublayer (336 in all) to Pre-LN's norms.

Everything is elementwise on two separate `(B, T, D)` tensors, so whole-model compile folds the read into the
sublayer's prologue and the mix and write into its epilogue. The same function written with the streams stacked as
one `(B, T, 2, D)` tensor and an `einsum` for the mix compiles to tiny batched matmuls and runs at 392 ms/step;
this version runs at 205 ms/step, 10% above Pre-LN's 186.6 ms.

The block at the end of `residual.py` registers the module in `sys.modules`: on torch 2.11, dynamo re-imports a
traced function's module by name, and `train_gpt.py` loads the entry file as module `residual` without registering
it, which otherwise fails with `No module named 'residual'` for any residual whose forward reads module globals.

## Seeds

| Seed | Final val loss | `train_time` | Log |
| - | - | - | - |
| 0 | 3.32991 | 512.362 s | [log](deep-residual-8936f6e4-0d25-4cbd-ac19-213f1185d346.txt) |
| 1 | 3.33105 | 513.039 s | [log](deep-residual-8579d7e4-bb41-469d-a46d-304602a3f955.txt) |
| 2 | 3.33526 | 512.356 s | [log](deep-residual-7c1f9724-db4b-4fbd-99c7-6e077dfb2f5a.txt) |
| 3 | 3.33497 | 513.190 s | [log](deep-residual-042fc2b8-327d-4e77-ae5f-8dfbbd0d5ca9.txt) |
| 4 | 3.33128 | 512.086 s | [log](deep-residual-e6596050-6983-41c2-8be8-64795ddf37a5.txt) |
| **Mean** | **3.33249** | **512.61 s** | |

## Against Pre-LN on the same stack

The Pre-LN record (596.9 s) was run on torch 2.10 with `--compile sublayer`, because whole-model compile gave NaN
gradients on torch 2.10. On torch 2.11 with `--compile model`, Pre-LN (seed 0) takes **531.8 s** for its 2850 steps
(186.6 ms/step, val loss 3.3332). Measured on the same stack, StaticHC2 is 3.6% faster: it needs 12% fewer steps
(2500 vs 2850) at a 10% higher step cost.

All at seed 0, torch 2.11, `--compile model`:

| Residual | ms/step | val loss at 2850 steps |
| - | - | - |
| Pre-LN | 186.6 | 3.3332 |
| StaticHC2 (this) | 204.7 | 3.3070 |
| 2-stream mHC, same elementwise form | 247.3 | 3.3023 |
| 2-stream dynamic HC, same elementwise form | 280.4 | 3.3159 |

## How the steps and lr were chosen

Seed 0, torch 2.11, `--compile model`:

| Steps | lr | Val loss | `train_time` |
| - | - | - | - |
| 2400 | 0.025 | 3.34088 | 491.9 s |
| 2450 | 0.025 | 3.33608 | 502.1 s |
| 2500 | 0.025 | 3.33235 | 512.0 s |
| 2550 | 0.025 | 3.32767 | 523.7 s |
| 2850 | 0.025 | 3.30701 | 583.5 s |
| 2500 | 0.02 | 3.33066 | 511.5 s |
| 2500 | 0.03 | 3.33565 | 513.0 s |
| 2500 | 0.035 | 3.33726 | 511.9 s |

lr 0.02 is the best of those tried at 2500 steps; lower lrs were not tried. 2500 steps leaves a margin over the
target rather than sitting on it (2450 steps at lr 0.025 lands at 3.33608).

The module docstring calls this "the same function as baselines/shc2.py": that is the stacked-tensor version
mentioned above, which is not in this repository.
