# Architecture consistency — TCCN V4

The detailed diagram in `assets/tccn-v4-architecture.png` represents the executed `notebooks/MMCTR_Competition.ipynb` configuration.

| Figure element | Verified implementation |
|:--|:--|
| Frozen multimodal table | `ContentHead.mm`, supplied 128-D embeddings |
| 49 row coordinates + 11 time | Base features, enhanced timing features, and time basis |
| Semantic selection | 6 latest + 6 older high-similarity items |
| Content heads | Base, target attention, dual stream, time context |
| Temporal branch | Shared factorized term + conditional term + seven local time-curve resolutions |
| Collaborative branch | Candidate + 24 history tokens, 64-D Transformer, residual crosses + MLP |
| Fusion | One prior + content + factorized + conditional + local + behavior logits; sigmoid once |
| Training | One loss/backward pass, three optimizer groups |
| Validation | 0.9035618868 ROC-AUC, best epoch 7, official labeled x2 validation partition |

**Figure annotation:** The original figure footer reads **0.903532** from an earlier V4 run; the uploaded notebook and `results/validation.json` record **0.9035618868**. The original figure is preserved at the user's request.

**Scope limits:** Component diagnostics are inference-only interventions, not retrained ablations. Row-local timestamp-derived features are used, but instructor/organizer permission for this feature interpretation is not certified. No Codabench test AUC is claimed.
