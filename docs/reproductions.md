# Independent reproductions

## R1: E07 with GloVe Wikipedia vs GloVe Twitter (2026-12-04)

Re-ran option A of [real_embeddings.md](real_embeddings.md) from a clean checkout of `c00453a` on a different machine.

| Item | Value |
|---|---|
| OS / Python | Windows 11 (10.0.26300), Python 3.12.10 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| `wiki100.gz` SHA-256 | `4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43` |
| `twitter100.gz` SHA-256 | `0b6c9522eccf92887b280bf2754c8e79cb82cb0c953125a75333dbae49d42288` |
| `data/glove/a.npy` SHA-256 | `8bfcf2cbbc57a67812f202da324fef670bdc795976594dd1478cb58b83ef8e8a` |
| `data/glove/b.npy` SHA-256 | `4b12224aed4679846e1e5dd6fca0d6083dd464ed72a7242853f2cb308b1c576e` |
| Command | `latentbridge-crossmodel --seeds 0 1 2 3 4 --emb-a data/glove/a.npy --emb-b data/glove/b.npy` |
| Output | `results/repro_glove_wiki_vs_twitter.json` |

Result: every recall metric (Stiefel, linear, relative, no alignment, shuffled control; @1 and @10) matches
`results/crossmodel_glove_wiki_vs_twitter.json` exactly. The Stiefel map defect differs by 1.4e-16
(2.625e-14 vs 2.639e-14), which is floating-point noise from a different BLAS/NumPy build.

Scope: this confirms the pipeline is deterministic and the published numbers are not a one-off. It does not
change their interpretation or limits (fixed ridge 1e-3 and 256 anchors, untuned).
