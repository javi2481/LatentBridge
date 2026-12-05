# Changelog

## 0.5.0 (2026-12-05)

Phase 2: audit of the E09 pipeline, corpus compression on real retrieval, and symbolic audit against retrieval impact (#13, #14, #15). PMTP is still not executed.

### Added
- Independent leak review of E09, byte-identical reproduction from an empty embedding cache, and SHA-256 of every embedding file a run reads (`embedding_files`; `scripts/attach_embedding_hashes.py` backfills the 13 published E09 JSONs only when a rerun reproduces every value) (#13).
- `embed()` rejects a cache file whose row count does not match the input texts (#13).
- E08 on BEIR (`latentbridge.compression`, `latentbridge.e08`, `scripts/e08_retrieval.py`): SEMQ vs per-vector-scaled uniform quantization at equal real container bytes, with direct and mapped queries (#14).
- Audit vs impact (`latentbridge.impact`, `scripts/audit_impact.py`): per-document cross of SEMQ `Floor` and reference-audit flags against isolated top-10 changes, plus joint nDCG@10 deltas (#15).

### Fixed
- `Codec.decode` returns rows in SEMQ's sorted id order; `compression.semq_roundtrip` restores the original order (#14).
- Skip the matched uniform level when none fits the SEMQ byte budget (#15).

### Findings (see README "Resultados v0.5")
- At ~4 bits per coordinate (7.4x smaller than FP32) retrieval barely changes; SEMQ beats uniform at equal bytes in only 1 of 24 comparisons. The large v0.2 gap came from a fixed-range uniform baseline.
- SEMQ `Floor` over-flags (50–96% of flagged documents change no top-10) and is blind to its own codec: with bins=8 it flags 0 documents while 664 (SciFact) and 717 (NFCorpus) change a top-10.
- The reference audit misses 82–89% of impactful documents under compression.

## 0.4.0 (2026-12-05)

Robustness of E09 and a working recipe for the orthonormal map: reverse direction, a second sender, a third dataset, centered maps and a label-free centering choice (#10, #11).

### Added
- E09 phase 1: configurable `bootstrap_e09.py` (`configs/e09_phase1.json`), reverse direction and a second sender (4 independent pairs), ArguAna as third dataset (24 conditions).
- `--ignore-identical-ids` (BEIR behaviour for ArguAna) and query-free transductive fits (`fit_mask`).
- `stiefel_centered` and `linear_centered` methods (subtract the sender fit mean before mapping).
- `tune_centering`, `stiefel_auto`, `linear_auto`: choose centering per map on fit pairs only (no queries, no labels).

### Findings
- Pure Stiefel collapses with an anisotropic sender (multilingual-e5-small); centering fixes it. Centered Stiefel beats centered linear in 17 of 24 conditions, never significantly worse.
- No mapping beats the sender alone with significance in any of 24 conditions.
- Label-free centering choice matches the test-optimal variant for Stiefel in 98% of choices (mean regret 0.0008 nDCG@10) but only 44% for linear. Stiefel auto beats linear auto in 17/24 conditions, never significantly worse; beats the oracle-best linear in 20/24.

## 0.3.0 (2026-12-05)

Real-embedding evaluation of the Stiefel (orthonormal) cross-model map. All results are measured locally; PMTP is still not executed.

### Added
- Independent reproduction of the E07 GloVe result on a second machine; exact match (`docs/reproductions.md`, #2).
- `latentbridge-crossmodel --tune`: ridge (1e-5..1e-1) and anchor count (64..2048) chosen on an internal validation split of training pairs only, with a leakage test (#3).
- Sentence-embedding E07 on 5,000 SciFact abstracts: `scripts/scifact_texts.py`; `make_embeddings.py` records library versions, Hugging Face commits, max sequence length and text prefixes; `run_files` attaches `embedding_meta` (#4, #7).
- E09 cross-model retrieval on BEIR (`latentbridge.retrieval`, `scripts/beir_retrieval.py`): queries embedded with A, mapped to B, searched in a B corpus; ceiling, A-only, unaligned floor, Stiefel, tuned linear, tuned relative and shuffled control; maps fitted on documents only (target corpus or an external corpus) (#5).
- E09 on a second dataset (NFCorpus), query and document prefix options (#5, #6, #7).
- Independent model pair (all-MiniLM-L6-v2 vs multilingual-e5-small) after measuring that bge-small, gte-small and e5-small-v2 share coordinates with MiniLM (#7).
- Paired bootstrap over queries with Holm correction (`paired_bootstrap`, `holm`, `scripts/bootstrap_e09.py`) (#8).

### Fixed
- `beir_retrieval.py` cache tags were hardcoded to SciFact; they now depend on dataset and prefixes (#6, #7).

### Findings (see README "Resultados v0.3")
- Stiefel beats tuned linear with significance in 8 of 12 E09 conditions and is never significantly worse.
- Translating queries is significantly worse than using the sender model alone in 12 of 12 (Stiefel) and 11 of 12 (linear) conditions.
- With the independent pair, the best map recovers ~75% (corpus fit) and ~52% (external fit) of the receiver's nDCG@10.

## 0.2.0

SEMQ controls with `Floor`, SEMQ compression (E08), multi-seed runs, synthetic E07 and E07 with GloVe (#1).

## 0.1.0

Reproducible lab skeleton: shared-memory reference transport, audit, Procrustes on synthetic data, quantization and polar retraction.
