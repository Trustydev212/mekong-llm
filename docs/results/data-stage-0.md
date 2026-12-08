# Stage 0 data report

Commit: produced by `python -m mekong.data.pipeline --sources wiki fw2hq` (seed 0) on raw samples from
`python -m mekong.data.download` (seed 0): FineWeb2-HQ vie_Latn 600M chars, Wikipedia vi (20231101) 250M chars.

## Result
| Split | Docs | Chars |
|---|---|---|
| train | 208,366 | 771.8M |
| val (0.5%, by doc-id hash) | 1,028 | 4.0M |

Roughly 0.2B tokens, the stage 0 target. HPLT v3 was skipped: its server returned HTTP 504 on 2026-12-08; planned for stage 1.

## What each rule removed
| Rule | Wikipedia docs | Wiki chars | FW2-HQ docs | FW2-HQ chars |
|---|---|---|---|---|
| too_short (wiki < 600, web < 300 chars) | 314,776 (92.1%) | 24.8% | 2,085 (1.1%) | 0.1% |
| not_vietnamese (marked letters < 8%) | 865 | 0.9% | 104 | 0.0% |
| repeated_lines (> 30% repeated) | 102 | 0.3% | 44 | 0.0% |
| encoding_error (U+FFFD or mojibake) | 7 | 0.0% | 51 | 0.1% |
| legacy_vni_encoding | 0 | 0.0% | 35 | 0.0% |
| too_long (> 200k chars) | 2 | 0.2% | 19 | 0.9% |
| few_function_words (web only) | n/a | n/a | 7 | 0.0% |
| exact + near duplicate (MinHash 14x8, 5-grams) | 7 | 0.0% | 266 | 0.2% |
| **kept** | **25,739 (7.5%)** | **73.3%** | **182,627 (98.1%)** | **98.2%** |

## Findings
- Vietnamese Wikipedia is ~92% bot stubs by article count ("X là một loài ..."), but only ~25% of its text.
- FineWeb2-HQ is already clean (98% kept); remaining junk is legacy VNI-encoded pages, machine-translated help pages and English definition pages.
- Rejected samples were read by hand; two fixes came from that: a dedicated VNI rule, and no function-word rule for Wikipedia (list-heavy articles are legitimate).

## Licences
FineWeb2-HQ: ODC-By 1.0 (+ Common Crawl terms). Wikipedia: CC BY-SA 3.0 / GFDL. Text is not redistributed; only scripts.
