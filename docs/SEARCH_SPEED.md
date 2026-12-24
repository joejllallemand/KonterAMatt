# Making the search cheaper: what was tested, 23-24 Dec 2026

Medium and Expert play out up to 100 sampled card distributions ("worlds") for every decision. On phones that
costs battery and up to 2.5 s per move. This page lists every idea tested to reduce that, with its price in
playing strength. **Nothing here is enabled on main or in the phone app.** The first test (early stop) has its
own page: [EARLY_STOP.md](EARLY_STOP.md).

Numbers are match points per deal for the cheaper bot against the full 100-world Expert search, on duplicate
deals (each deal played twice with swapped teams). "+-" is one standard error: a result smaller than about two
of them can be chance. For scale: Expert beats Medium by 0.085, and Expert without search loses 0.25.
"Work" is the share of play-outs still computed.

## Summary
1. **Faster arithmetic costs no strength at all.** 98% of the search time in the browser was network
   arithmetic. In WebAssembly SIMD it runs 9.5x faster and picks the same moves (branch `wasm-simd`).
2. **First-trick cards need no search** as long as Konter/Matt calls are still searched: +0.000 +- 0.008 at ~67% work.
3. Adding the early stop with z = 3 brings the work to ~41% for Expert at -0.003 +- 0.004
   per deal (branch `phone-light`).
4. **Medium needs the first-trick search.** With both rules it loses 0.029 +- 0.006, so `phone-light` gives Medium only the
   early stop (-0.015 +- 0.007). Its network is weaker, so the search has more to correct.
5. **More worlds make Expert stronger:** 300 instead of 100 gain +0.020 +- 0.006, more than any retrained network did with
   search. With the lighter rules, up to 300 worlds
   gives +0.007 +- 0.006: no clear gain over today's Expert, at about the same search time per deal as the full 100.

## Matches
| Variant (Expert) | Deals | Result per deal | Work |
|---|---|---|---|
| early stop z 1.5 | 4,000 | -0.026 +- 0.015 | 46% |
| early stop z 2 | 12,000 | -0.023 +- 0.009 | 57% |
| early stop z 2, other program (`eval_gpu`) | 12,000 | -0.016 +- 0.009 | 57% |
| trick 1 without any search | 12,000 | -0.007 +- 0.008 | 61% |
| trick 1 without any search, `eval_gpu` | 12,000 | -0.012 +- 0.009 | 61% |
| **trick-1 cards without search, calls searched** | 12,000 | **+0.000 +- 0.008** | ~67% |
| trick 1 without any search + early stop z 3 | 12,000 | -0.015 +- 0.008 | ~38% |
| **trick-1 cards without search, calls searched + early stop z 3** | 48,000 | **-0.003 +- 0.004** | ~41% |
| the same for Medium, against full Medium | 24,000 | -0.029 +- 0.006 | ~41% * |
| only early stop z 3 for Medium, against full Medium | 24,000 | -0.015 +- 0.007 | ~77% * |
| **300 worlds instead of 100**, no other change | 24,000 | **+0.020 +- 0.006** | 300% |
| lighter rules (trick-1 cards without search, early stop z 3), up to 300 worlds | 24,000 | +0.007 +- 0.006 | ~91% * |

\* search time measured in the browser engine over 40 deals (Expert with both rules: 39%); the other values come from the benchmark below.

The two programs use the same deals but different random worlds, so their results are two measurements of the
same thing. (The first 12,000 of the 48,000 deals for Expert with both rules gave -0.010 +- 0.008.)

## Decision benchmark
Matches need 12,000 deals to see a difference of 0.02. The benchmark is far more precise and reuses saved play-outs:
~90,000 decisions from 5,000 Expert self-play deals, each with 500 worlds. A variant sees worlds 1-100; its
choice is then rated with worlds 101-500, which it has not seen. "Loss" is per deal, for one team.

| Variant | Loss per deal | Work | Same move |
|---|---|---|---|
| early stop z 1.5 / 2 / 2.5 / 3 | 0.025 / 0.015 / 0.012 / 0.010 | 46 / 57 / 65 / 71% | 98.2 - 99.5% |
| drop clearly losing moves, z 1.5 / 2 / 2.5 / 3 | 0.034 / 0.021 / 0.017 / 0.016 | 33 / 43 / 53 / 61% | 96.7 - 99.1% |
| trick 1 without search | 0.006 | 61% | 97.0% |
| trick 1 with 20 worlds | 0.071 | 69% | 93.6% |
| trick 1 with 40 worlds | 0.030 | 77% | 95.7% |
| always 50 worlds | 0.047 | 50% | 91.6% |
| always 30 worlds | 0.102 | 30% | 87.0% |
| trick-1 cards without search + early stop z 3 | 0.015 | 41% | 97.0% |
| skip the search when the network is sure (gap > 0.5) | 0.030 | 88% | 99.5% |
| skip the search when the network is sure (gap > 1.0) | 0.010 | 96% | 99.9% |
| shorter play-outs: 3 tricks, then the network's estimate | 0.070 | 69% | 90.4% |
| shorter play-outs: 2 tricks / 1 trick | 0.219 / 0.502 | 50 / 28% | 84 / 79% |
| network alone, no search | 0.24 - 0.26 | 0% | 90% |

What this shows:
- **A small search is worse than none in trick 1** (later tricks: see the next section). 20 worlds in trick 1 cost ten times more than using the network alone:
  with few worlds the noise overrules a good network. Reduce the search by stopping when the answer is clear,
  not by fixing a lower number.
- **Dropping losing moves early** is no better than the early stop at the same work, and combining the two adds nothing.
- **"The network is sure" is a bad signal.** Skipping those decisions (gap > 0.5) saves 12% of the work and loses 12% of
  what the search is worth, so they need the search as much as any other decision.
- **Shorter play-outs** fail because the network's estimate in the middle of a deal is less reliable than
  playing the deal out.

Matches and benchmark agree where both exist (network alone: 0.25 in both).

## Small searches by trick
Same benchmark (90,179 decisions), split by trick: gain over the network alone, points per deal for one team, with
the usual head start of 0.2. Standard errors are at most 0.004 per row and 0.007 for the whole deal.

| | 8 worlds | 16 | 30 | 50 | 100 |
|---|---|---|---|---|---|
| Matt/Konter calls | -0.028 | -0.014 | -0.006 | -0.002 | +0.002 |
| trick 1 | -0.111 | -0.064 | -0.034 | -0.012 | +0.004 |
| trick 2 | -0.050 | -0.006 | +0.020 | +0.036 | +0.049 |
| trick 3 | +0.006 | +0.041 | +0.061 | +0.069 | +0.078 |
| trick 4 | +0.047 | +0.067 | +0.078 | +0.082 | +0.085 |
| trick 5 | +0.028 | +0.032 | +0.035 | +0.037 | +0.038 |
| whole deal | -0.108 | +0.056 | +0.154 | +0.209 | +0.256 |

A small search hurts while most cards are hidden and helps from trick 3 on. The likely reason: early in the deal the
results differ a lot from world to world, and the network already plays well there.

## Browser engine in WebAssembly (branch `wasm-simd`)
`web/engine.js` contains a small SIMD kernel for the network's hidden layers (assembled by `tools/wasm_mlp.js`)
and falls back to the old JavaScript where it is not available (iPhones before iOS 16.4).

| Measured in Node on the same 51 decisions | ms per world |
|---|---|
| JavaScript (live version) | 17.8 |
| WebAssembly SIMD | 1.87 (9.5x faster, same 51 moves) |
| WebAssembly SIMD, wide 4x1024 network | 8.3 |

In the real app in headless Chrome, full matches with save and restore at all three levels: average Expert move
835 ms -> 44-53 ms and slowest 2,835 ms -> 390-490 ms, with the lighter search rules (`phone-light`) included.
Medium with its lighter rule: 113 ms on average, slowest 832 ms.
Network outputs differ from JavaScript by at most ~4e-6. **Not tried on a real phone yet.**

## Time per move with more worlds
WebAssembly engine in Node on the PC, Expert, 40 deals, four searching players, with a GPU match running alongside:

| Search | Per deal | Median searched move | 95% below | Slowest |
|---|---|---|---|---|
| full, 100 worlds | 3.9 s | 173 ms | 717 ms | 940 ms |
| lighter rules, up to 100 | 1.5 s | 39 ms | 405 ms | 491 ms |
| lighter rules, up to 200 | 2.6 s | 49 ms | 760 ms | 1,081 ms |
| lighter rules, up to 300 | 3.5 s | 35 ms | 1,217 ms | 1,501 ms |
| full, 300 worlds | 11.6 s | 497 ms | 2,215 ms | 2,527 ms |

The strength tests have no time limit. On a slow phone the 2.5 s limit can cut the hardest moves short.

## Reproduce
```powershell
# benchmark data on the GPU (~600 MB each), then the tables above
.venv\Scripts\python -m tools.search_benchmark --deals 5000 --out data\searchbench
.venv\Scripts\python -m tools.search_bench_score --data data\searchbench
.venv\Scripts\python -m tools.search_bench_by_trick --data data\searchbench
.venv\Scripts\python -m tools.search_benchmark2 --deals 5000 --out data\searchbench2
.venv\Scripts\python -m tools.search_bench2_score --data data\searchbench2
# a match: options after "!" (early stop) and "#" (t1 = worlds in trick 1, calls=search, prune=z)
.venv\Scripts\python -m konter.rl.eval_gpu --a "search:checkpoints/expert.pt:100~0.2!3#t1=0,calls=search@checkpoints/belief_expert.pt" --b "search:checkpoints/expert.pt:100~0.2@checkpoints/belief_expert.pt" --deals 12000 --games 2048 --max-sims 200000
```
