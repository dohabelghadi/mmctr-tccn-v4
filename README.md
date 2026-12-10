<div align="center">

# Temporal Collaborative Cross Network (TCCN V4)

### Multimodal Click-Through Rate Prediction · MMCTR Track 2

**WWW 2025 EReL@MIR Challenge · MicroLens_1M_x2**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-neural%20model-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-MicroLens__1M__x2-214f8b)](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)
[![Challenge](https://img.shields.io/badge/Competition-MMCTR%20Track%202-317e66)](https://erel-mir.github.io/challenge/mmctr-track2/)

**Validation ROC-AUC: 0.903562 · Validation log loss: 0.301186 · Best epoch: 7**

[Architecture](#2-model-architecture) · [Results](#5-experimental-results) · [Reproduction](#7-reproduction-on-kaggle) · [Limitations](#9-limitations-and-compliance)

</div>

> **Summary.** TCCN V4 is a **single end-to-end click-through prediction network** that combines frozen multimodal video content, time-dependent engagement, and collaborative sequence behavior. Three complementary branches learn scalar contributions that are **added in logit space** and transformed into a click probability. The submitted notebook is the executed V4 experiment, with its original output cells preserved.

| Experiment | Observed outcome |
|:--|--:|
| **TCCN V4 — validation ROC-AUC** | **0.9035618868** |
| Validation log loss | 0.3011856447 |
| Selected training epoch | 7 |
| Training examples | 6,155,540 |
| Validation examples | 340,220 |
| Unlabeled test examples | 343,025 |

*These are the saved notebook's **local official-split validation** results, not a hidden-test Codabench score. The detailed figure retains its earlier annotation of 0.903532; this README uses the newer execution's 0.903562.*

## Contents

1. [Problem formulation](#1-problem-formulation)
2. [Model architecture](#2-model-architecture)
3. [Data preprocessing and representation](#3-data-preprocessing-and-representation)
4. [Learning and implementation](#4-learning-and-implementation)
5. [Experimental results](#5-experimental-results)
6. [Interpretation and diagnostics](#6-interpretation-and-diagnostics)
7. [Reproduction on Kaggle](#7-reproduction-on-kaggle)
8. [Configuration and output artifacts](#8-configuration-and-output-artifacts)
9. [Limitations and compliance](#9-limitations-and-compliance)
10. [Method design: decisions and alternatives](#10-method-design-decisions-and-alternatives)
11. [Full training and selection protocol](#11-full-training-and-selection-protocol)
12. [Results: behavior and diagnostic interpretation](#12-results-behavior-and-diagnostic-interpretation)
13. [Scientific validity, limitations and compliance](#13-scientific-validity-limitations-and-compliance)
14. [Reuse, troubleshooting and repository notes](#14-reuse-troubleshooting-and-repository-notes)

15. [References and repository structure](#15-references-and-repository-structure)

## 1. Problem formulation

### 1.1 Objective

Given a candidate micro-video, its side information, an impression timestamp, and a user's interaction history, estimate the binary click probability:

$$
\hat p = P(y=1\mid i,t,x,H_i),\qquad \hat p\in[0,1].
$$

The official evaluation target is **ROC-AUC**, which assesses the relative ranking of clicked and non-clicked impressions. **Log loss** provides a complementary measure of predictive confidence.

### 1.2 Official dataset

The experiment uses the **MicroLens_1M_x2** version and its supplied train/validation/test partitions. The Kaggle notebook checks row counts and user separation rather than synthesizing a new split.

| File | Purpose | Rows |
|:--|:--|--:|
| `train.parquet` | Labeled training interactions, histories, context | 6,155,540 |
| `valid.parquet` | Labeled evaluation interactions | 340,220 |
| `test_unlabeled.parquet` | Unlabeled impressions for prediction | 343,025 |
| `item_info.parquet` | Video tags and supplied 128-dimensional embeddings | Item table |

The model consumes the provided 128-dimensional item embeddings, candidate and history IDs, item tags, engagement features, and timestamp-derived coordinates. The notebook's verification cells check the original split and require a GPU. Dataset files are intentionally **not** redistributed here.

### 1.3 Design motivation

A single content encoder cannot model all causes of a click. TCCN separates three complementary signals:

- **Content relevance:** whether the candidate video resembles the user's interests.
- **Temporal dynamics:** whether preferences and item engagement vary with impression time.
- **Sequential behavior:** how recently viewed items, tags, and candidate-conditioned interactions predict the next click.

These branches are trained together with one binary objective. This is **not an ensemble of separately trained predictors**.

## 2. Model architecture

![Detailed TCCN V4 research architecture](assets/tccn-v4-architecture.png)

*Figure 1. TCCN V4. The diagram shows feature construction, semantic content modeling, factorized and local temporal modeling, a collaborative Transformer/Cross Network, and additive-logit click prediction. The figure footer contains the earlier observed AUC of 0.903532; the final uploaded notebook reports 0.903562.*

### 2.1 Overview

Let $z_{\mathrm{content}}$, $z_{\mathrm{temporal}}$, and $z_{\mathrm{behavior}}$ be scalar branch logits, and let $z_{\mathrm{prior}}$ represent the baseline click log-odds. The model computes

$$
\begin{aligned}
z &= z_{\mathrm{prior}}+z_{\mathrm{content}}+z_{\mathrm{temporal}}+z_{\mathrm{behavior}},\\
\hat p &= \sigma(z)=\frac{1}{1+\exp(-z)}.
\end{aligned}
$$

The temporal logit itself is composed of factorized, conditional, and local-curve terms. All trainable branches receive gradients from the **same** click-prediction loss.

### 2.2 Input and feature construction

The input processing assembles a candidate ID, timestamp, likes/views categories, tags, and bounded history slices. For each example the implementation builds:

| Representation | Role |
|:--|:--|
| Main row features | Engagement and deterministic impression-context coordinates |
| 11-dimensional temporal basis | Normalized time, nonlinear and harmonic time coordinates |
| 12 semantic history slots | Recent interactions and selected semantically related history |
| 24 collaborative history slots | Recent and related historical items conditioned on the candidate |
| Frozen 128-D item embedding | Supplied multimodal item information; padding item remains zero |

The model uses a **row-local** feature profile (`PROFILE="row_only"`), with `ROW_ENHANCED=True` in the uploaded run. The code disables the extended population-feature path. The engineered temporal transformations remain subject to the competition/instructor's feature-use interpretation (see Section 9).

### 2.3 Branch A — Content and semantic relevance

A trainable linear layer projects the **frozen 128-D** item representation into a **24-D content space**. The semantic branch then combines four scalar terms:

| Component | Computation | Intended information |
|:--|:--|:--|
| Base content head | MLP over candidate content + row features | Baseline candidate relevance |
| Candidate-aware attention | Candidate query against historical keys, with time/position biases | History most relevant to this candidate |
| Dual-interest head | Compares recent and longer-term interests | Short-term versus persistent preference |
| Time-context head | Content plus the 11-D temporal basis and context | Time-dependent semantic relevance |

When history is missing, masking prevents padded items from acting as genuine interactions. The four contributions combine into $z_{\mathrm{content}}$.

### 2.4 Branch B — Temporal dynamics

The temporal branch combines three mechanisms:

**Shared factorization.** Factor tables operate over several time resolutions (32, 256, 2048, and 8192 bins). Content-conditioned factors and trainable sparse item factors interact with those temporal tables.

**Conditional temporal context.** A multilayer perceptron relates time coordinates to content and row features.

**Local temporal curves.** Sparse item-specific curves capture changes across finer resolutions (1, 4, 16, 64, 256, 512, and 1024 bins).

Together these produce the temporal contribution:

$$z_{\mathrm{temporal}}=z_{\mathrm{factorized}}+z_{\mathrm{conditional}}+z_{\mathrm{local}}.$$

Sparse parameter groups use their own update rules; temporal smoothness and magnitude penalties regularize item/time effects.

### 2.5 Branch C — Collaborative sequential behavior

The collaborative branch integrates three representations for every candidate/history item:

- **48-D projected multimodal content** (from the frozen 128-D table),
- **32-D learned item-ID embedding**,
- **16-D learned tag representation**.

After projection into a shared **64-D token space**, the branch adds candidate-aware pair features, position/age information, and interaction-stream embeddings. It processes a candidate token and up to **24 history items** through a **one-layer Transformer encoder with four attention heads** (64-D hidden state; feed-forward dimension 128).

The sequence is summarized using candidate/target attention, recent-history pooling, and max pooling. The fused representation combines sequence summaries and row/temporal features before passing through **three residual low-rank cross layers** and a deep multilayer perceptron. The result is a scalar behavioral logit, $z_{\mathrm{behavior}}$.

This design combines explicit interaction crosses with a learnable nonlinear pathway; it does not rely on user-ID memorization.

### 2.6 Final fusion

The model adds the branch logits and a prior, then applies the sigmoid **once** at the end. Adding logits is not the same as averaging probabilities. Inference outputs a probability for every official test row in its original order.

## 3. Data preprocessing and representation

The notebook performs these operations inside the original execution:

1. Locate the attached official x2 dataset and verify archive integrity when configured.
2. Load item metadata, tags and the frozen embedding table (item ID 0 reserved as padding).
3. Pack history slots and compute mask-aware semantic and collaborative histories.
4. Compute row-local features and fit normalization/temporal boundaries on training information.
5. Assert expected official split sizes, and check disjoint users across partitions.
6. Construct the normalized time coordinates and 11-D temporal basis.
7. Train and evaluate without using validation/test labels as training targets.

The exact preprocessing implementation—not a rewritten approximation—is in [`notebooks/MMCTR_Competition.ipynb`](notebooks/MMCTR_Competition.ipynb).

## 4. Learning and implementation

### 4.1 Objective

Training uses **binary cross-entropy with logits**, supplemented by model-specific regularization:

$$
\mathcal{L}=\frac{1}{N}\sum_{n=1}^N
\left[-y_n\log \sigma(z_n)-(1-y_n)\log(1-\sigma(z_n))\right]
+\mathcal{R}_{\mathrm{temporal}}+\mathcal{R}_{\mathrm{behavior}}.
$$

The supplied multimodal embeddings remain **frozen**; learned projections and other trainable network parameters update by backpropagation.

### 4.2 Selected configuration

| Setting | Uploaded V4 run |
|:--|:--|
| Profile | `row_only` (enhanced row-local features enabled) |
| Random seed | 42 |
| Batch size | 2,048 |
| Maximum epochs | 12 |
| Early-stop patience | 4 (minimum 4 epochs) |
| Semantic projection | 128 → 24 |
| Collaborative history | 24 slots, 18 recent |
| Transformer | 1 layer, 4 heads, width 64, FFN 128 |
| Collaborative dropout | 0.20 |
| Collaborative cross module | 3 residual low-rank cross layers |
| Factor rank | 16 |
| Dense learning rate | 0.00085 |
| Factor learning rate | 0.0025 |
| Behavior embedding learning rate | 0.0015 |
| Validation selection | Highest ROC-AUC |

The implementation includes separate optimizers for dense and sparse parameter groups. Their updates arise from the **same model loss**, not separately trained branches.

### 4.3 Reproducibility controls

The notebook fixes random seeds, validates schema/row counts, runs implementation smoke checks, records the best checkpoint, and exports predictions in the official required order. GPU numerical behavior may vary across devices and library versions; reproducibility is **not** claimed to be bit-identical without a fresh full run.

## 5. Experimental results

### 5.1 Validation performance

| Measure | Saved result |
|:--|--:|
| **Best validation ROC-AUC** | **0.9035618868** |
| Validation log loss at selected epoch | 0.3011856447 |
| Best ROC-AUC epoch | 7 |
| Reference V4 experiment recorded previously | 0.903532 |
| Official Codabench test ROC-AUC | **Not verified** |

> **Note:** The lowest recorded validation log loss occurs at epoch 6, while the selected checkpoint is epoch 7 because the selection criterion is ROC-AUC. These are different metrics and need not select the same epoch.

### 5.2 Validation history

| Epoch | ROC-AUC | Log loss |
|--:|--:|--:|
| 1 | 0.872843 | 0.339717 |
| 2 | 0.889663 | 0.317579 |
| 3 | 0.895933 | 0.308511 |
| 4 | 0.899832 | 0.303058 |
| 5 | 0.901686 | 0.301204 |
| 6 | 0.903106 | **0.299981** |
| **7** | **0.903562** | 0.301186 |
| 8 | 0.903110 | 0.302201 |
| 9 | 0.903001 | 0.303902 |
| 10 | 0.902625 | 0.306557 |
| 11 | 0.901520 | 0.309709 |

The rise in loss after its minimum, together with the decline in AUC after epoch 7, is consistent with late-training overfitting. The selected checkpoint remains the best by ROC-AUC.

Full numeric records: [`results/epoch_metrics.csv`](results/epoch_metrics.csv) and [`results/validation.json`](results/validation.json).

## 6. Interpretation and diagnostics

The three-branch design combines different views of click behavior. Its results establish that the **joint model** performs well on the official labeled x2 validation partition. They do **not** by themselves establish a causal gain for every subcomponent.

The notebook reports **inference-only** component diagnostics: selected logit components are removed or isolated during evaluation **without retraining**. Consequently those rows are *not* controlled ablations and should not be presented as independent model scores.

The validation split is user-disjoint, so target users have no learned train-time user-ID vectors. This is one reason content and candidate-conditioned history representations are central to the design.

## 7. Reproduction on Kaggle

### 7.1 Requirements

- Kaggle GPU notebook (the uploaded run used an NVIDIA Tesla T4).
- Official MicroLens_1M_x2 attached as Kaggle input.
- Python packages imported by the notebook, principally PyTorch, NumPy, pandas, PyArrow, and scikit-learn.

### 7.2 Execution

1. Open [`notebooks/MMCTR_Competition.ipynb`](notebooks/MMCTR_Competition.ipynb) in Kaggle.
2. Attach **MicroLens_1M_x2**. The notebook's dataset locator can search the Kaggle input directory.
3. Enable **GPU** in notebook settings.
4. Keep the reference configuration unless explicitly testing a new experiment.
5. Select **Run All**, or **Save Version → Save & Run All** to preserve generated outputs in Kaggle.
6. Check reported row counts, validation metrics, saved best checkpoint and submission archive.

The exported candidate submission is stored under `/kaggle/working/tccn_v4/<run_identifier>/submission.zip`. Upload it to Codabench only after checking the archive format and competition-rule eligibility.

### 7.3 Expected output

| Artifact | Purpose |
|:--|:--|
| Best model checkpoint | Selected network and optimization state |
| Validation metrics/history | Performance by epoch and selected checkpoint |
| Diagnostic component report | Inference-only analysis of branch effects |
| `submission.zip` | Unlabeled test predictions in official row order |

Check exact filenames under the run directory printed by Kaggle. Large datasets, model checkpoints and submission archives are excluded from this public repository.

## 8. Configuration and output artifacts

**Entry point:** [`notebooks/MMCTR_Competition.ipynb`](notebooks/MMCTR_Competition.ipynb) is self-contained; no V1/V2/V3/V5/V6 notebook is required.

**Source of metrics:** Saved execution outputs in the uploaded notebook; extracted into the lightweight `results/` files for easy review. We have **not** rerun training in this repository-building step.

**Research use:** The repository separates the experiment (executed notebook), the report (README/results), and the architecture diagram. Changing values in the README never changes model weights or validation outcomes.

## 9. Limitations and compliance

| Consideration | Status |
|:--|:--|
| Official labeled validation | Evaluated: 340,220 rows |
| Hidden-test Codabench score | Not verified here |
| Single end-to-end model | Yes: three branches, one joint loss |
| Supplied multimodal embeddings | Frozen |
| Ensembles, tree models, external pretrained replacements | Not used |
| Timestamp-derived row-local transformations | Used; permission should be checked against task interpretation |
| Automated competition-rule certification | `compliance_certified: false` in saved notebook |
| Replication on multiple random seeds | Not documented for this V4 execution |
| Structural component ablation with retraining | Not performed in this package |

The notebook's `row_only` profile does not by itself prove organizer acceptance of every engineered feature. **Do not label the submission "rule-certified" until the competition's requirements have been checked.**

## 10. Method design: decisions and alternatives

This section specifies *why* each block exists, distinguishes design intent from measured evidence, and is not a claim that every alternative was benchmarked.

| Design decision | Mechanism in this notebook | Why it is useful | Evidence level |
|:--|:--|:--|:--|
| Frozen supplied 128-D embeddings | `Embedding.from_pretrained(..., freeze=True)` | Retain the challenge's provided content representation while training lightweight task-specific projections | Verified in code |
| Multi-timescale temporal modeling | Shared time factors and sparse local curves | Model both broad time trends and item-specific variations | Verified structure; no separate retrained ablation |
| Two history views | 6 recent + 6 similar for semantic; 18 recent + 6 older similar for behavioral | Combine near-term interests with relevant older signals | Verified preprocessing |
| Target-aware semantic attention | Candidate query against masked past videos | Prefer historical evidence relevant to the current candidate | Verified code |
| Candidate-conditioned Transformer | Current candidate token, candidate/history pair encoder, position/age/stream embeddings | Contextualize sequence history for the item being scored | Verified code |
| Low-rank crosses + deep pathway | Three rank-48 residual crosses, parallel deep MLP | Learn explicit interaction structure and nonlinear corrections | Verified code |
| Additive fusion in logit space | A fixed prior plus three learned branch logits | Train one coherent probabilistic model | Verified forward pass |
| Three optimizer groups | AdamW, SparseAdam, count-preconditioned local-table SGD | Treat dense parameters, sparse factors, and large local lookup tables differently | Verified training step |
| Row-only profile | Population feature path disabled | Restrict inputs to per-example data and supplied metadata | Code-level fact; feature permission not certified |

### 10.1 Exactly what is learned

The supplied multimodal table $E\in\mathbb{R}^{N_{\rm item}\times128}$ is **not updated**. Trainable components include the 128→24 semantic projection, candidate/history attention projections, four semantic prediction heads, factorized temporal tables, content-to-factor network, sparse item factors, conditional temporal MLP, local time curves, 32-D item-ID embeddings, 16-D tag embeddings, 48-D content projection inside the behavioral pathway, sequence encoder, cross layers and prediction layers.

There are **not** three separately trained predictors: the forward pass creates all logit terms, forms one binary cross-entropy objective, invokes **one backward pass**, and steps the parameter groups.

### 10.2 Exact semantic signal construction

For a candidate $i$ with normalized embedding $e_i$ and a retained history $H$, the preprocessing calculates similarity $s_{ij}=\langle e_i/\|e_i\|_2, e_j/\|e_j\|_2\rangle$ for non-padding historical videos $j$. The representation then retains:

- the latest **six** historical videos, newest first;
- the **six most similar older videos**, excluding those six most recent;
- a paired log-age bucket for each slot, with zero denoting padding.

The semantic head first maps the **raw** frozen embedding to $a_i=W_{24}e_i$; its base term uses the candidate, the latest item, and their elementwise product together with the row features. The target-attention term uses $q_i=W_q a_i$ and historical keys $k_j=W_k a_j$:

$$
\alpha_j=\operatorname{softmax}_{j\in H}\left(\frac{q_i^\top k_j}{\sqrt{24}}+b_{\mathrm{age}(j)}+b_{\mathrm{slot}(j)}\right),\quad
h_i=\sum_{j\in H}\alpha_j a_j.
$$

The output MLP scores $[a_i,h_i,a_i\odot h_i]$. The dual-interest term computes **two separately masked attention pools** (recent and similar older). It is included only when both portions contain valid history. The time-context term combines the candidate content vector, the row-local features and the 11-D temporal basis.

### 10.3 Feature engineering — source-level description

The code constructs a **49-dimensional** main row vector $x$ as **19 base features + 16 additional timing features + 14 periodic/time coordinates**. The first 19 features cover history length, engagement levels, four periodic functions of impression time, candidate/latest cosine similarity, maximum/mean/squared-mean history similarity, similarity over the latest four interactions, tag-overlap statistics, candidate repeat frequency, latest-item equality, and age-bucket summaries. The additional 16 features include logarithmic ages, multiple recency windows, time-decayed similarity/tag/repetition, age since the candidate or closest-match was viewed, and timing since the preceding interaction. Fourteen extra continuous/periodic coordinates are appended later by the temporal-coordinate cell.

**History filtering is strict:** item ID 0 is padding, every real history timestamp must precede the impression time, missing modalities are not silently substituted, and history/time offsets must agree.

### 10.4 Temporal basis and locality

The factorized temporal pathway uses four shared resolutions: **32 / 256 / 2048 / 8192** bins, each returning a rank-16 basis plus a global bias. A content-conditioned factor and an item-specific sparse residual interact with this basis:

$$
z_{\mathrm{factor}}(i,t)=\sum_{k\in\{32,256,2048,8192\}}\left[b_k(t)+\frac{\langle v^{\mathrm{content}}_{i,k}+v^{\mathrm{sparse}}_{i,k},\phi_k(t)\rangle}{\sqrt{16}}\right].
$$

This is a descriptive form of the code's interpolated temporal lookup. The additional **conditional** term is an MLP over $[x,a_i,B(t),\phi(t)]$; **local** curves use sparse item-time bins at **1 / 4 / 16 / 64 / 256 / 512 / 1024** resolutions and linear interpolation. Their regularization uses training-only frequency masses to temper item-specific overfitting. Time normalization is fitted from training timestamps and reused for validation/test.

### 10.5 Behavioral branch — tensor trace

| Stage | Input/output dimensions | Implementation detail |
|:--|:--|:--|
| Item token ingredients | 48 content + 32 ID + 16 tags = **96** | Content projection, trainable sparse embeddings, masked mean tag pooling |
| Token projection | 96 → **64** | LayerNorm and SiLU |
| Candidate-conditioned pair | 3×64 → **64** | Historical token, candidate token and product |
| Sequence | **25×64** | Candidate plus 24 history slots |
| Transformer | **1 layer, 4 heads, FFN 128** | Pre-normalization, GELU, padding mask |
| History summaries | **7×64** vectors in total | Candidate token, Transformer target token, attention pool, recent-4 mean, max pool, and two interaction products |
| Combined feature vector | **524** | Seven 64-D vectors + 16 engagement + 49 row + 11 time |
| Fused hidden representation | **192** | LayerNorm and SiLU |
| Cross layers | 3 layers, rank-48 transformation on 192-D state | Residual crosses with LayerNorm |
| Deep path | 192 → 192 → **96** | Nonlinear MLP |
| Prediction | (192+96)=288 → 96 → **1** | Behavioral scalar logit |

The Transformer can process padded histories without treating them as observed items. Users are represented through their provided history and per-impression context rather than a learned cross-user identifier table.

### 10.6 Implementation mapping

| What to inspect | Code location inside the standalone notebook |
|:--|:--|
| Frozen embedding + semantic attention | `ContentHead` |
| Factorized temporal basis | `FactorizedTimeHead` |
| Behavioral Transformer + cross layers | `CollaborativeCrossHead` |
| Overall prediction and local curves | `JointCTR.forward` |
| Three optimizers | `make_optimizers` and `FrequencyPreconditionedSGD` |
| One shared backward pass | `one_step` |
| History packing and candidate similarity | `pack_histories`, `row_features` |
| Exact label/row checks | `read_split` |
| Training/selection | Training cell's epoch loop and `predict` |
| File output and schema assertions | `export_submission` |

## 11. Full training and selection protocol

### 11.1 Epoch schedule and parameter groups

| Parameter family | Optimizer | Initial LR | Additional setting |
|:--|:--|--:|:--|
| Dense trainable parameters | AdamW | 0.00085 | Weight decay 0.0001; dense gradient norm clipped to 5 |
| Sparse item temporal factors | SparseAdam | 0.0025 | $(\beta_1,\beta_2)=(0.9,0.99)$ |
| Sparse ID and tag embeddings | SparseAdam | 0.0015 | Same sparse optimizer, distinct parameter group |
| Local item/time curves | Frequency-preconditioned SGD | 1.0 epoch-scale step | Uses train-only lookup masses, curvature and per-table penalty |

For the first three epochs, learning-rate multipliers are 1. Thereafter, dense and factor learning rates decay with a cosine schedule to a floor fraction; local-table updates follow a different decay factor. The code records the effective learning rate, training loss, train-sample AUC, validation AUC/log loss, elapsed seconds and peak GPU memory at each epoch. It does **not** declare mixed-precision training; the observed run used the T4 with FP32 parameter updates.

### 11.2 Selection and early stopping

The notebook uses **up to 12 epochs**, `PATIENCE=4`, and `MIN_EPOCHS=4`. It stores `best.pt` whenever validation ROC-AUC improves and `last.pt` with training and optimizer state after each epoch. The recorded run **trained 11 epochs**, but selected the **epoch-7 checkpoint**. Choosing the minimum log-loss checkpoint would instead favor epoch 6. The test submission uses the **best-AUC checkpoint**, not the final epoch's weights.

### 11.3 Output files and expected checks

The execution writes a run directory under `/kaggle/working/tccn_v4/row_only_<configuration-hash>/`. Typical artifacts include `config.json`, `metrics.csv`, `best.pt`, `last.pt`, `best_evaluation.json`, `validation_slices.csv`, `validation_components.csv`, `validation_probabilities.npy`, and `submission.zip`. No checkpoint or original dataset is committed to this repository.

The submission archive must contain one `prediction.csv` with columns **`ID,Task1&2`**, exactly **343,025** finite probabilities in **[0,1]**, and a one-to-one match with original test IDs. The export function checks ZIP integrity, correct header/ID alignment, and CSV serialization round-trip.

### 11.4 Reproducibility status

| Check | Recorded execution / this repository |
|:--|:--|
| Kaggle GPU + full x2 train and validation | Recorded in the notebook output |
| File sizes, schema and split labels | Checked by code; official row counts printed |
| Train/valid and train/test user overlap | **0** in saved run |
| Train click prior | ~0.20 in saved run |
| Best epoch/model restoration | Checked in inference cell |
| Local implementation smoke check | Passed in recorded notebook |
| Exact bitwise replay from a second full run | **Not established** |
| Official hidden-test performance | **Not available in this repository** |
| Organizer approval of derived temporal inputs | **Not certified** |

## 12. Results: behavior and diagnostic interpretation

![Validation ROC-AUC by epoch](assets/validation-learning-curve.png)

*Figure 2. ROC-AUC on the original user-disjoint labeled validation set. The peak is epoch 7. The figure is generated strictly from `results/epoch_metrics.csv`.*

### 12.1 History-length slices

| Observed non-padding history | Validation rows | ROC-AUC |
|:--|--:|--:|
| All examples | 340,220 | **0.903562** |
| 0–3 | 0 | Not estimable |
| 4–10 | 233,015 | **0.905929** |
| 11+ | 107,205 | **0.898319** |

The short-history slice does not contain any examples in this split, so **do not** infer performance for cold-start users with zero history. Slice scores describe correlation, not isolated causal effects.

### 12.2 Inference-only branch diagnostics

| Scoring modification on the same trained network | ROC-AUC | Log loss |
|:--|--:|--:|
| Full joint prediction | **0.903562** | **0.301186** |
| Content term + prior | 0.611865 | 0.490182 |
| Local temporal curves + prior | 0.695056 | 0.466684 |
| Factorized temporal term + prior | 0.823226 | 0.390583 |
| Conditional temporal head + prior | 0.490271 | 0.500289 |
| Behavioral term + prior | 0.799030 | 0.416566 |
| Full network minus local curves | 0.896729 | 0.310852 |
| Full network minus shared factorized + conditional terms | 0.825935 | 0.407966 |
| Full network minus semantic contribution | 0.900763 | 0.303920 |
| Full network minus behavioral contribution | 0.858555 | 0.351318 |

**Interpretation rule:** These are logit interventions applied **at inference time**, not fresh retrainings. The table establishes the numerical importance of terms for this fitted model; it does not establish that a corresponding reduced architecture would converge to the same score. In particular, adding the conditional-only prior gives a weak standalone ranking but the conditional term can still aid the full fused model.

### 12.3 What should be tested next (not claimed as achieved)

A publishable causal component study would separately retrain the model without semantic attention, without the temporal factorization, without local curves, and without the cross/Transformer branch under identical seeds, splits and training budgets. Multi-seed user-group bootstrap intervals would also help quantify uncertainty around the 0.903562 AUC. Neither study has been performed for the released execution.

## 13. Scientific validity, limitations and compliance

### 13.1 What the experiment supports

- A **single neural** TCCN V4 model was trained and evaluated on the original x2 user-disjoint partition.
- Its saved best checkpoint achieved **0.9035618868 validation ROC-AUC at epoch 7**.
- The score is calculated across all **340,220** labeled validation examples.
- The model predicted **343,025** unlabeled test examples, and a ZIP was produced.

### 13.2 What it does not support

- It does **not** establish a Codabench public/private test score or competition position.
- It does **not** demonstrate a 0.95 ROC-AUC result.
- It does **not** show that every branch is independently beneficial when retrained.
- It does **not** establish that timestamp transformations are permitted by the organizer's intended feature restrictions.
- It does **not** demonstrate exact numerical reproducibility across Kaggle GPU types or package updates.

### 13.3 Feature compliance and isolation

The code uses timestamp-derived row-local periodic features and age coordinates. Although the `row_only` profile disallows extended population features and the history logic never reads future interactions from a single impression, **organizer/instructor approval of these derived features remains unverified**. The notebook intentionally records `compliance_certified: false`. A repository should not substitute its own compliance statement for an organizer ruling.

The user-disjoint train/validation/test split rules out direct user-ID memorization across these partitions, but does not by itself prove that every engineered feature is legally permitted or that all temporal correlations are causally valid.

### 13.4 Attribution and relation to prior work

TCCN V4 integrates established building blocks—attention, Transformer encoding, factorized temporal lookups, low-rank feature crosses and MLPs. The contribution documented in this repository is their **specific single-model integration and reproducible evaluation**. Claims about novelty relative to the broader CTR literature would require a separate systematic literature review and fully controlled baselines.

## 14. Reuse, troubleshooting and repository notes

### 14.1 Adaptation map

| Goal | Edit/check in notebook |
|:--|:--|
| Change model width/depth | `ContentHead`, `CollaborativeCrossHead` |
| Change optimizer learning rates | `CFG`, `make_optimizers` |
| Change history selection | `row_features`, `behavior_recent`, `behavior_len` |
| Change temporal resolutions | `shared_bins`, `bins`, `penalties` |
| Disable row-enhanced features | `ROW_ENHANCED` (changes the model configuration and reported score) |
| Resume an existing run | `RESUME=True`, matching run directory/checkpoint hash |
| Select a different checkpoint criterion | Training cell (requires new experiment, not a documentation edit) |

### 14.2 Troubleshooting

| Symptom | Likely cause | Check |
|:--|:--|:--|
| Dataset not found | Kaggle dataset not attached | `DATA_DIR` and input listing |
| GPU error | GPU not enabled | Kaggle Settings → Accelerator |
| Different x2 row counts | Wrong dataset variant or file mismatch | `EXPECTED_ROWS` assertions |
| Failed user-disjoint assertion | Mixed or corrupted splits | User overlap diagnostic |
| Out of memory | Training/input tensors staged on GPU | `STAGE_ON_GPU`, batch size |
| Resume checkpoint rejected | Changed configuration or missing files | `RESUME` and run-key directory |
| Submission rejected | Wrong ZIP member/column spelling | `prediction.csv` with `ID,Task1&2` |

### 14.3 Public repository policy

Only **source notebooks, architecture artwork and light-weight measured metrics** are included. Dataset archives, generated test predictions and learned weights are excluded to keep the repository readable and avoid distributing competition data. No license is implied until the repository owner adds one after checking redistribution rights.

## 15. References and repository structure

### 15.1 References

- [MMCTR Track 2 — challenge description](https://erel-mir.github.io/challenge/mmctr-track2/)
- [Official Codabench competition](https://www.codabench.org/competitions/5372/)
- [MicroLens_1M_x2 dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)
- [Official MMCTR challenge baseline repository](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [Attention Is All You Need — Vaswani et al.](https://arxiv.org/abs/1706.03762)
- [Deep & Cross Network V2 — Wang et al.](https://arxiv.org/abs/2008.13535)

### 15.2 Repository contents

```text
mmctr-tccn-v4/
├── README.md
├── ARCHITECTURE_CHECK.md
├── .gitignore
├── assets/
│   ├── tccn-v4-architecture.png
│   └── validation-learning-curve.png
├── notebooks/
│   └── MMCTR_Competition.ipynb
└── results/
    ├── epoch_metrics.csv
    └── validation.json
```

**Attribution:** TCCN V4 combines established neural-network components (attention, factorization, Transformer encoding, and cross interactions) in the reported configuration. No claim is made that these underlying techniques were invented here. The architecture diagram and implementation review are documented in [`ARCHITECTURE_CHECK.md`](ARCHITECTURE_CHECK.md).


