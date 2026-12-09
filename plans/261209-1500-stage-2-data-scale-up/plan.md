# Stage 2 data: from 2B to about 20B clean Vietnamese tokens, quality first

Status: **draft, awaiting user decisions** (see "Open questions"). Written 2026-12-09.

## Why
- **Data is too small for 1B.** A 1B model at about 20 tokens/parameter needs about 20B tokens. We have 1.95B unique tokens; about 4 passes is the most data reuse that stays close to fresh data (Muennighoff et al. 2023).
- **Quality matters more than size.** The user's priority is dataset quality. Stage 1 showed that a crude edu filter keeps a narrow genre and costs 0.33x compute in web bpb. Quality selection needs a better judge and must be measured, not assumed.

## What exists (measured 2026-12-09 on the Hub)

| Source | Size (parquet) | Licence | Used so far |
|---|---|---|---|
| FineWeb2-HQ `vie_Latn` | 63 GB, 72 files | ODC-By | ~7.2B chars (~1/9) |
| FineWeb-2 `vie_Latn` | 130 GB, 31 files | ODC-By | none |
| Legal: th1nhng0 / tmquan (overlap) | 4.4 / 26.6 GB | Art. 15 VN copyright law; packaged CC-BY / Apache | none |
| sailor2 sea-synthetic (vi) | 64 GB | Apache-2.0 (20% from UltraChat) | none |
| Wikisource vi, eBible vie1934, VJOL (CC BY only) | small | CC BY-SA / PD / CC BY | none |

Full ranked source list with licences: `reports/Nguồn dữ liệu tiếng Việt hiếm.md`.

## Phases
1. **Provenance manifest:** for each source, record the URL, download date, licence, robots/TDM status and file hashes. Written before any download. This is the data card.
2. **Bulk web:** all of FineWeb2-HQ vi, processed in independent chunks.
   - FineWeb-2 already ran MinHash dedup per language, so chunk-local dedup is enough.
   - The validation split stays deterministic by document id, and the stage-1 val files are kept for comparisons.
3. **Curated blocks:** legal (text only, template dedup, 5–10% of the mix cap), Wikisource, eBible, VJOL CC-BY.
4. **Quality judge v2** (phase 08 of stage 1, drafted): Qwen4-35B-A3B on the home GPU scores samples on the PRRC-style axes; a small scorer is trained on those labels.
5. **Proxy experiments** (pre-registered, 3+ seeds, equal tokens):
   - Every new source or selection rule is tested at 10M and confirmed at 91M.
   - Each is judged by benchmarks + discourse + bpb, reported as a compute multiplier.
   - Multi-seed 10M runs go to Kaggle (free T4, fp16) once the trainer has an fp16 path.

## Where it runs
- Data jobs must not share the A100 VM with the long run. A RAM spike or a full disk would kill training. Global MinHash on about 19M docs needs tens of GB of RAM.
- **Candidates:**
  - Kaggle CPU sessions: free, 4 cores, ~30 GB RAM. Fits chunked processing.
  - A Colab CPU session: very cheap in CU.
  - The A100 VM after the long run: costly.

## Open questions (user)
1. Start judge v2 (Qwen4 on the home GPU) now? The earlier answer was "tạm chưa".
2. Run data processing on Kaggle CPU (free, slower) or on a Colab CPU session?
3. sea-synthetic: test it as a 10M ablation, or skip it? It is synthetic, and 20% of it derives from UltraChat.
