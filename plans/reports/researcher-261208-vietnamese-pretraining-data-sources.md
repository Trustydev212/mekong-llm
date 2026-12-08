# Vietnamese pretraining data sources (research, 2026-12-08)

Source: researcher agent report, saved by the lead. Token counts use each source's own tokenizer (not comparable).

## Candidates
| Source | Vi size | Licence | Notes | Use? |
|---|---|---|---|---|
| FineWeb-2-HQ `epfml/FineWeb2-HQ` vie_Latn | 4.0M docs, 59 GB | ODC-By + CC ToU | Top 10% of FW2 by XLM-R classifier (2502.10361) | **Yes, #1** |
| HPLT v3 `HPLT/HPLT3.0` vie_Latn | 145M docs, 234 GB, ~142B tok | CC0 packaging | OpenLID 2.0, global dedup, no quality classifier | **Yes, #2 (filter first)** |
| Wikipedia (build from dumps.wikimedia.org/viwiki) | ~1.3M articles | CC BY-SA | Clean, factual | **Yes, #3** |
| FineWeb-2 `HuggingFaceFW/fineweb-2` vie_Latn | 61M docs, 130 GB download | ODC-By | MinHash per language | Stage 1, after cross-dedup |
| Official legal/admin text (government sources) | ? | Likely not copyrighted (IP Law Art. 15, verify) | Domain text | Stage 1, verify law |
| MADLAD-400 vi | 251 GB dedup | Conflict (odc-by vs CC-BY-4.0) | Noisy | Only if resolved |
| CulturaX vi | 57.6M docs | Gated, mC4/OSCAR terms | Cleaned | Only if gate/ToU accepted |
| OSCAR 23.01, binhvq news, VietVault, vitco, vitweb, thuvienphapluat bodies, NC book sets | - | suspended / discontinued / conflict / no dedup / © | - | **Avoid** |

Not found: Vietnamese FineWeb-Edu style set, Vietnamese code corpus. Vi math is small (licences unverified).

## Published Vietnamese mixtures
- PhoGPT-4B (2311.02945): 102B tok; ~70% mC4, 18% OSCAR, 8% news, 2.5% legal, <1% books/medical/wiki.
- Sailor (2404.03608) / Sailor2 (2502.12982): MADLAD + CC100 + wiki; cleaning removed 31%, dedup 11%; fastText top-20% annealing.
- Vi-Mistral-X (2403.15470): CulturaX vi 55M docs -> 7.3M kept, 8.3B tok.

## Licence rules for this repo
- Publish scripts, hashes and URLs; never redistribute text shards.
- Attribute ODC-By sources in docs. Wikipedia is share-alike.
- Review licences again before releasing model weights.

## Unresolved
1. Real token counts of FW2-HQ vi and HPLT3 vi with our tokenizer.
2. Cross-source overlap FW2 vs HPLT3 (both Common Crawl).
3. IP Law Art. 15 exact text for legal documents.
