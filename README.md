# GROUP38_CENG313 — Image Matching Challenge 2025

![Course](https://img.shields.io/badge/Course-CENG313-blue)
![Group](https://img.shields.io/badge/Group-38-green)
![Python](https://img.shields.io/badge/Python-3-yellow)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange)

> **Course:** CENG313 &nbsp;|&nbsp; **Project:** Kaggle Image Matching Challenge 2025 &nbsp;|&nbsp; **Group:** 38

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Group Information](#2-group-information)
3. [Dataset Summary](#3-dataset-summary)
4. [Assignment 1 — Exploratory Data Analysis](#4-assignment-1--exploratory-data-analysis)
5. [Assignment 1 — Baseline Models](#5-assignment-1--baseline-models)
6. [Assignment 2 — Method Pipeline](#6-assignment-2--method-pipeline)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Experiment Results](#8-experiment-results)
9. [Repository Structure](#9-repository-structure)
10. [Setup and How to Run](#10-setup-and-how-to-run)
11. [Progress Log](#11-progress-log)
12. [Kaggle Submission History](#12-kaggle-submission-history)

---

## 1. Project Overview

This project is based on the [Kaggle Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025). The challenge consists of two tasks: grouping a mixed collection of images into the scenes they show (images that belong to no scene are outliers), and estimating the camera pose (rotation `R` and translation `t`) of every image within its scene.

| Assignment | Notebook | Focus |
|---|---|---|
| **Assignment 1** | [`assignment1_eda_baseline.ipynb`](assignment1_eda_baseline.ipynb) | Exploratory data analysis and feature-based clustering baselines (SIFT and ORB). |
| **Assignment 2** | [`assignment2_solution.ipynb`](assignment2_solution.ipynb) | Improved pipeline with learned matching and geometric verification, compared with the Assignment 1 baseline. |

## 2. Group Information

**Group ID:** 38 &nbsp;|&nbsp; **Repository:** `ceng313-2026/GROUP38_CENG313`

| Name | Student ID | GitHub | Main Contribution |
|---|---|---|---|
| Şeyma Nur Dağdelen | 24118080036 | [@seyma26n](https://github.com/seyma26n) | Exploratory Data Analysis (EDA), DINOv2 Global Retrieval, Top-k Candidate Selection, Two-Stage Outlier Pruning, SfM Integration, Camera Pose Evaluation, Ablation Experiments, Error Analysis and Kaggle Submission Testing. |
| Umida Salyyeva | 23118080411 | [@Umida0105](https://github.com/Umida0105) | Baseline Models, Evaluation Metrics, Core Matching Pipeline (ALIKED + LightGlue, MAGSAC++), Main Comparison & Kaggle Submission Export |

## 3. Dataset Summary

We use the training data of the Image Matching Challenge 2025, which contains images of several datasets with scene labels and camera poses (rotation matrices and translation vectors). The data is not stored in this repository (Kaggle rules and file size); see [Section 10](#10-setup-and-how-to-run).

The experiments use three validation subsets:

| Subset | Images | Ground-Truth Scenes | Purpose |
|---|---:|---:|---|
| `stairs` | 51 | 2 | Repetitive structures |
| `imc2023_haiper` | 54 | 3 | Visually similar scenes |
| `noisy_subset` | 115 | 5 (+10 outliers) | `stairs` + `imc2023_haiper` + unrelated outlier images |

> **Note:** Ground-truth scene labels are used **only** to evaluate the predicted clusters. They are never provided to the clustering algorithms.

**How the `noisy_subset` is built.** `build_noisy_subset` in `src/data.py` takes all images of `stairs` and `imc2023_haiper` and adds 10 outlier images from the other training datasets. The other images are shuffled with `seed = 42`, at most one image is kept per external `(dataset, scene)` pair, and the first ten are used, so every outlier comes from a different scene. Outliers get the scene label `outliers`. The split is saved as `splits/noisy_subset.csv` with the columns `dataset`, `scene` and `image`.

| Scene | stairs_split_1 | stairs_split_2 | fountain | chairs | bike | outliers | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Images in `noisy_subset` | 28 | 23 | 23 | 16 | 15 | 10 | 115 |

## 4. Assignment 1 — Exploratory Data Analysis

The EDA investigates the dataset through seven analyses:

| # | Analysis | Description |
|---|---|---|
| 4.1 | Dataset Overview | Dataset structure, column names, data types, number of images, and dataset–scene combinations. |
| 4.2 | Dataset Quality Check | Missing values, duplicate records, and potential data quality issues. |
| 4.3 | Image Distribution Analysis | Distribution of images across datasets and scenes using descriptive statistics and visualizations. |
| 4.4 | Scene and Outlier Analysis | Number of scenes per dataset, and the analysis of outlier images and their distribution. |
| 4.5 | Image Resolution Analysis | Image dimensions, aspect ratios, and megapixel distributions for the selected datasets. |
| 4.6 | Visual Similarity Analysis | Visual comparison of images from the same scene and from different scenes to understand matching challenges. |
| 4.7 | Camera Pose Analysis | Rotation matrices and translation vectors, validation of pose data formats, and visualization of camera positions for a selected scene. |

## 5. Assignment 1 — Baseline Models

We implemented two feature-based image clustering baselines built on local feature extraction, descriptor matching, graph construction, and weighted Louvain community detection. Both are evaluated on the same Stairs and Haiper subsets.

### 5.1 Baseline 1 — SIFT + FLANN + Weighted Louvain

**Parameters:** `nfeatures = 1000`, ratio test = `0.75`, minimum good matches = `20`, Louvain `resolution = 1.0`, `seed = 42`. FLANN uses a KD-tree index. On Stairs, 1,275 image pairs were compared and 419 had at least 20 good matches.

1. Extract SIFT keypoints and descriptors from each image.
2. Match descriptors between image pairs using FLANN.
3. Apply Lowe's Ratio Test (threshold = 0.75).
4. Construct a weighted image-matching graph.
5. Connect image pairs with at least 20 good matches.
6. Apply weighted Louvain community detection to obtain image clusters.
7. Evaluate the predicted clusters against ground-truth scene labels.

### 5.2 Baseline 2 — ORB + BFMatcher + Weighted Louvain

**Parameters:** `nfeatures = 1000`, ratio test = `0.75`, minimum good matches = `20`, Louvain `resolution = 1.0`, `seed = 42`.

1. Extract ORB keypoints and binary descriptors.
2. Match descriptors using BFMatcher with Hamming distance.
3. Apply Lowe's Ratio Test (threshold = 0.75).
4. Construct a weighted image-matching graph.
5. Connect image pairs with at least 20 good matches.
6. Apply weighted Louvain community detection.
7. Evaluate the predicted clusters using the same metrics as Baseline 1.

Both baselines share the same clustering approach, so the comparison isolates the effect of **SIFT-based vs. ORB-based** feature matching.

## 6. Assignment 2 — Method Pipeline

The Assignment 2 pipeline keeps the weighted Louvain clustering of Assignment 1 and replaces the stages that caused its errors (false links between visually similar scenes and missed links across viewpoint changes):

```text
images
  -> global retrieval (DINOv2): top-k candidate pairs           src/retrieval.py
  -> ALIKED keypoints + LightGlue matching                      src/models.py: LocalFeatureMatcher
  -> MAGSAC++ fundamental-matrix verification                   src/models.py: verify_pairs
  -> weighted adjacency matrix of inliers (>= min_inliers)      src/models.py: build_weighted_adjacency
  -> weighted Louvain communities                               src/models.py: cluster_from_adjacency
  -> two-stage outlier pruning                                  src/outliers.py: prune_outliers_two_stage
  -> SfM data preparation and COLMAP database integration       src/sfm.py
  -> Geometric verification and incremental reconstruction      src/sfm.py
  -> Predicted-cluster reconstruction and pose evaluation      src/sfm.py
  -> submission.csv for the hidden test set (Kaggle notebook)   src/submission.py
```

| Stage | Assignment 1 baseline | Assignment 2 pipeline |
|---|---|---|
| Candidate pairs | all pairs | top-k pairs from global retrieval |
| Local features | SIFT | ALIKED (`kornia`) |
| Matching | FLANN + ratio test | LightGlue (`kornia`) |
| Verification | none | MAGSAC++ (`cv2.USAC_MAGSAC`, 1 px, confidence 0.999) |
| Edge weight | good-match count (≥ 20) | verified inlier count (≥ `min_inliers`) |
| Clustering | weighted Louvain | weighted Louvain |
| Outlier filtering | None | Two-stage graph-based outlier pruning |

- **ALIKED + LightGlue.** ALIKED computes keypoints and 128-dimensional descriptors with a light network; LightGlue matches two feature sets with a transformer that attends to both images jointly, instead of applying a fixed distance ratio.
- **MAGSAC++ verification.** Correct matches of one rigid scene satisfy one epipolar geometry `x2ᵀ F x1 = 0`; accidental matches between different scenes do not. Only verified inliers are counted.
- **Weighted adjacency matrix.** `A[i, j]` is the number of verified inliers of images `i` and `j` if it reaches `min_inliers`, and `0` otherwise. The same Louvain clustering as in Assignment 1 is applied, so the comparison isolates the matching and verification stages.
- **Interfaces.** Candidate pairs enter as a table with the columns `image1` and `image2`; an optional `resize_fn(image) -> (resized, scale)` controls the input resolution; an optional `postprocess(graph, clusters)` hook receives the clusters for outlier filtering.
- **Structure-from-Motion (SfM).** Custom ALIKED keypoints and LightGlue matches are imported into a COLMAP database. Geometric verification and incremental reconstruction are performed using PyCOLMAP to estimate camera poses and reconstruct sparse 3D points.

## 7. Evaluation Metrics

| Metric | Description |
|---|---|
| **Adjusted Rand Index (ARI)** | Agreement between predicted clusters and ground-truth scene labels. |
| **Pairwise Precision** | Fraction of image pairs predicted to be in the same cluster that are correct. |
| **Pairwise Recall** | Fraction of actual same-scene image pairs that are successfully grouped together. |
| **Pairwise F1-score** | Harmonic mean of pairwise precision and recall. |

Outlier images belong to no scene: for the ARI each outlier forms its own group, and two outliers are never counted as a correct same-scene pair.

## 8. Experiment Results

### 8.1 Assignment 1 Baseline Results (SIFT vs. ORB)

| Dataset | Method | ARI | Precision | Recall | Pairwise F1 |
|---|---|---:|---:|---:|---:|
| Stairs | SIFT | **0.4559** | 0.7963 | **0.6070** | **0.6888** |
| Stairs | ORB | 0.2329 | 0.7866 | 0.3154 | 0.4502 |
| Haiper | SIFT | **0.6650** | 0.6657 | **1.0000** | **0.7993** |
| Haiper | ORB | 0.1835 | **1.0000** | 0.1444 | 0.2523 |

#### Discussion

- **SIFT outperformed ORB on both datasets** in terms of ARI and Pairwise F1-score.
- On **Stairs**, SIFT reached an ARI of 0.4559 versus 0.2329 for ORB.
- On **Haiper**, SIFT reached an ARI of 0.6650 versus 0.1835 for ORB.
- Although ORB achieved a precision of 1.0000 on Haiper, its recall of only 0.1444 shows that many images of the same scene were not grouped together.

#### Limitations observed (SIFT baseline)

- **Stairs:** 6 clusters were produced although there are only 2 ground-truth scenes (over-segmentation).
- **Haiper:** all 23 Fountain images were grouped correctly, but the 15 Bike and 16 Chairs images were merged into one cluster. This explains the perfect recall (1.0000) with lower precision (0.6657).
- Visually similar images from different scenes can create misleading graph edges.
- Possible improvements: geometric verification (e.g., RANSAC) and more robust edge selection.

Overall, SIFT-based feature matching provides a stronger baseline for the selected clustering experiments, and these results serve as reference points for developing and evaluating improved methods in Assignment 2.

### 8.2 Assignment 2: Main Comparison on the Three Validation Subsets

Final configuration: DINOv2 Top-10 retrieval, ALIKED + LightGlue at 1024 px, MAGSAC++ (1 px, 0.999), `min_inliers = 15`, weighted Louvain and two-stage outlier pruning. Single run on a Colab GPU; source: `results/main_comparison.csv`.

| Subset | Pipeline | Pairs Matched | Clusters | ARI | Precision | Recall | Pairwise F1 | False Edges | Merged Clusters | Attached Outliers | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stairs | A1: SIFT + FLANN → Louvain | 1275 | 6 | **0.4559** | **0.7963** | **0.6070** | **0.6888** | 168 | 2 | 0 | 103.42 |
| stairs | A2: Top-10 + ALIKED + LightGlue + MAGSAC++ → Louvain + pruning | 381 | 6 | 0.2313 | 0.7857 | 0.3138 | 0.4485 | 80 | 4 | 0 | **19.77** |
| imc2023_haiper | A1: SIFT + FLANN → Louvain | 1431 | 2 | 0.6650 | 0.6657 | **1.0000** | **0.7993** | 161 | 1 | 0 | 180.61 |
| imc2023_haiper | A2: Top-10 + ALIKED + LightGlue + MAGSAC++ → Louvain + pruning | 326 | 5 | **0.7032** | **1.0000** | 0.6402 | 0.7806 | 0 | 0 | 0 | **26.98** |
| noisy_subset | A1: SIFT + FLANN → Louvain | 6555 | 4 | 0.3364 | 0.3634 | **0.7367** | 0.4867 | 1396 | 3 | 10 | 228.00 |
| noisy_subset | A2: Top-10 + ALIKED + LightGlue + MAGSAC++ → Louvain + pruning | 792 | 17 | **0.5555** | **0.6765** | 0.5807 | **0.6249** | 87 | 2 | 0 | **51.54** |

**Discussion**

- **noisy_subset:** the clearest improvement. ARI goes from 0.3364 to 0.5555, false edges from 1,396 to 87, and none of the 10 outliers is attached to a scene cluster any more. Recall drops (0.7367 → 0.5807) because the sparser graph splits some scenes.
- **imc2023_haiper:** verification removes all 161 false edges, so *bike* and *chairs* are no longer merged (precision 1.0). ARI improves slightly, but F1 is a bit lower than the baseline, whose perfect recall came from the merge itself; A2 splits the 3 scenes into 5 clusters.
- **stairs:** A2 is worse than the baseline (ARI 0.2313 vs. 0.4559). False edges halve, but the two staircases are so similar that wrong pairs still pass MAGSAC++, and Top-10 retrieval misses most true pairs (Section 8.7).
- **Runtime:** A2 is 4.4–6.7 times faster because only the top-10 pairs are matched.

### 8.3 Ablation: `min_inliers` Threshold

Effect of the minimum number of verified inliers per graph edge, measured on the graph before outlier pruning. *False edges* connect images of different scenes; *merged clusters* contain two or more real scenes. Source: `results/min_inliers_ablation.csv`.

| Subset | `min_inliers` | Clusters | Edges | False Edges | False Edge Rate | Merged Clusters | Attached Outliers | ARI | Pairwise F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stairs | 15 | 6 | 213 | 80 | 37.56% | 4 | 0 | **0.2313** | **0.4485** |
| stairs | 25 | 8 | 133 | 46 | 34.59% | 4 | 0 | 0.1805 | 0.3958 |
| stairs | 40 | 12 | 88 | 32 | 36.36% | 5 | 0 | 0.0280 | 0.2303 |
| imc2023_haiper | 15 | 5 | 201 | 0 | 0.00% | 0 | 0 | **0.7032** | **0.7806** |
| imc2023_haiper | 25 | 5 | 155 | 0 | 0.00% | 0 | 0 | **0.7032** | **0.7806** |
| imc2023_haiper | 40 | 5 | 130 | 0 | 0.00% | 0 | 0 | **0.7032** | **0.7806** |
| noisy_subset | 15 | 12 | 421 | 87 | 20.67% | 2 | 6 | **0.5494** | **0.6204** |
| noisy_subset | 25 | 17 | 290 | 48 | 16.55% | 2 | 3 | 0.5448 | 0.6141 |
| noisy_subset | 40 | 22 | 220 | 34 | 15.45% | 2 | 3 | 0.4860 | 0.5553 |

![min_inliers ablation](figures/min_inliers_ablation.png)

**Selected threshold: `min_inliers = 15`.** A higher threshold removes false edges, but it removes even more correct edges, so scenes break into more clusters and ARI never improves. 15 is best on `stairs` and `noisy_subset` and ties on `imc2023_haiper`, which has no false edges at any threshold.

### 8.4 DINOv2 Global Retrieval and Top-k Ablation

DINOv2 (ViT-S/14) produces 384-dimensional, L2-normalised global embeddings. For each image the k most similar images by cosine similarity are kept as candidate pairs; self-pairs and duplicates are removed. Source: `experiments/topk_ablation/retrieval_ablation.csv`.

| Subset | Method | Candidate Pairs | Reduction (%) | Candidate Precision | Candidate Recall | Retrieval Time (s) |
|---|---|---:|---:|---:|---:|---:|
| stairs | Top-5 | 194 | 84.78 | 0.6495 | 0.1997 | 3.79 |
| stairs | Top-10 | 381 | 70.12 | 0.5879 | 0.3550 | 3.79 |
| stairs | Top-20 | 712 | 44.16 | 0.5084 | 0.5737 | 3.79 |
| stairs | All pairs | 1275 | 0.00 | 0.4949 | 1.0000 | 0.00 |
| imc2023_haiper | Top-5 | 177 | 87.63 | 0.9944 | 0.3682 | 9.50 |
| imc2023_haiper | Top-10 | 326 | 77.22 | 0.9908 | 0.6757 | 9.50 |
| imc2023_haiper | Top-20 | 605 | 57.72 | 0.7769 | 0.9833 | 9.50 |
| imc2023_haiper | All pairs | 1431 | 0.00 | 0.3340 | 1.0000 | 0.00 |
| noisy_subset | Top-5 | 408 | 93.78 | 0.7402 | 0.2723 | 13.05 |
| noisy_subset | Top-10 | 792 | 87.92 | 0.6907 | 0.4932 | 13.05 |
| noisy_subset | Top-20 | 1501 | 77.10 | 0.5543 | 0.7502 | 13.06 |
| noisy_subset | All pairs | 6555 | 0.00 | 0.1692 | 1.0000 | 0.00 |

Downstream effect of k with 1024 px images, `min_inliers = 15` and two-stage pruning. Total runtime includes retrieval but not model loading. Source: `experiments/topk_ablation/topk_ablation.csv`.

| Subset | Method | Candidate Pairs | Clusters | ARI | Precision | Recall | Pairwise F1 | Total Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| stairs | Top-5 | 194 | 9 | 0.1829 | 0.8393 | 0.2235 | 0.3529 | 17.13 |
| stairs | Top-10 | 381 | 6 | **0.2313** | 0.7857 | 0.3138 | **0.4485** | 22.77 |
| stairs | Top-20 | 712 | 6 | 0.0488 | 0.5486 | 0.2504 | 0.3439 | 33.06 |
| stairs | All pairs | 1275 | 5 | 0.0873 | 0.5783 | 0.3043 | 0.3988 | 45.35 |
| imc2023_haiper | Top-5 | 177 | 6 | 0.5936 | 1.0000 | 0.5230 | 0.6868 | 28.61 |
| imc2023_haiper | Top-10 | 326 | 5 | **0.7032** | 1.0000 | 0.6402 | **0.7806** | 37.45 |
| imc2023_haiper | Top-20 | 605 | 5 | 0.5588 | 0.8604 | 0.5544 | 0.6743 | 51.83 |
| imc2023_haiper | All pairs | 1431 | 5 | 0.2899 | 0.6071 | 0.3912 | 0.4758 | 74.73 |
| noisy_subset | Top-5 | 408 | 20 | 0.5425 | 0.7487 | 0.5077 | 0.6051 | 45.63 |
| noisy_subset | Top-10 | 792 | 17 | **0.5555** | 0.6765 | 0.5807 | **0.6249** | 62.60 |
| noisy_subset | Top-20 | 1501 | 16 | 0.4654 | 0.5404 | 0.5789 | 0.5590 | 89.31 |
| noisy_subset | All pairs | 6555 | 9 | 0.4101 | 0.4705 | 0.5825 | 0.5205 | 213.51 |

![Top-k ablation](figures/topk_ablation.png)

**Discussion**

- Top-10 has the highest ARI and pairwise F1 on all three subsets, so k = 10 is used everywhere else.
- Matching all pairs is slower *and* worse: the extra pairs are mostly different-scene pairs, and some of them pass verification and link scenes together.
- Compared with all pairs, Top-10 cuts the total runtime by 49.8% on `stairs`, 49.9% on `imc2023_haiper` and 70.7% on `noisy_subset`.
- The weak point is candidate recall: at k = 10 only 35.5% of the true same-scene pairs of `stairs` are retrieved.

See [dinov2_embedding_test.ipynb](tests/dinov2_embedding_test.ipynb) for the unit and integration tests of the retrieval module.

### 8.5 Image Resolution Ablation (512 px vs. 1024 px)

Maximum image side of 512 px or 1024 px (aspect ratio kept). Top-10 pairs, ALIKED + LightGlue, MAGSAC++, `min_inliers = 15` and two-stage pruning are fixed. Runtime covers matching, verification and clustering, but not retrieval or model loading. Source: `experiments/resolution_ablation/resolution_ablation.csv`.

| Subset | Resolution | Clusters | ARI | Precision | Recall | Pairwise F1 | Edges | False Edges | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stairs | 512 | 22 | -0.0013 | 0.4912 | 0.0887 | 0.1503 | 183 | 72 | 16.85 |
| stairs | 1024 | 6 | **0.2313** | 0.7857 | 0.3138 | **0.4485** | 213 | 80 | 19.23 |
| imc2023_haiper | 512 | 20 | 0.4590 | 1.0000 | 0.3891 | 0.5602 | 156 | 0 | 21.90 |
| imc2023_haiper | 1024 | 5 | **0.7032** | 1.0000 | 0.6402 | **0.7806** | 201 | 0 | 27.73 |
| noisy_subset | 512 | 34 | 0.4430 | 0.6398 | 0.4373 | 0.5196 | 349 | 82 | 37.58 |
| noisy_subset | 1024 | 17 | **0.5555** | 0.6765 | 0.5807 | **0.6249** | 421 | 87 | 47.37 |

![Resolution ablation](figures/resolution_ablation.png)

**Discussion.** 1024 px is better on every subset. At 512 px fewer correct pairs reach 15 inliers, so the scenes fall apart into many small clusters (22, 20 and 34 clusters) and recall drops. The time saved at 512 px is small (14–26%), so 1024 px is kept.

### 8.6 Two-Stage Outlier Detection and Pruning

The pruning runs after weighted Louvain and works on the existing graph:

- **Cluster-level pruning** marks weak clusters using their median and maximum edge weights.
- **Node-level pruning** marks weakly connected images using degree, weighted degree and the strongest edge weight.

Rejected images become single-image clusters; nothing is removed from the graph. The saved 1024 px adjacency matrices are reused, so only clustering and pruning are repeated. Source: `experiments/outlier_pruning_ablation/outlier_pruning_ablation.csv`.

| Subset | Stage | Clusters | ARI | Precision | Recall | Pairwise F1 | Detected Outliers | Attached Outliers | False Outliers | Pruning Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stairs | Before pruning | 6 | 0.2313 | 0.7857 | 0.3138 | 0.4485 | 0 | 0 | 1 | – |
| stairs | After pruning | 6 | 0.2313 | 0.7857 | 0.3138 | 0.4485 | 0 | 0 | 1 | 0.0037 |
| imc2023_haiper | Before pruning | 5 | 0.7032 | 1.0000 | 0.6402 | 0.7806 | 0 | 0 | 0 | – |
| imc2023_haiper | After pruning | 5 | 0.7032 | 1.0000 | 0.6402 | 0.7806 | 0 | 0 | 0 | 0.0040 |
| noisy_subset | Before pruning | 12 | 0.5494 | 0.6660 | 0.5807 | 0.6204 | 4 | 6 | 1 | – |
| noisy_subset | After pruning | 17 | **0.5555** | **0.6765** | 0.5807 | **0.6249** | **10** | **0** | 1 | 0.0070 |

![Outlier pruning ablation](figures/outlier_pruning_ablation.png)

**Discussion.** On `noisy_subset` the pruning detects all 10 outliers (4 before) without adding a false outlier or lowering recall. On the two clean subsets the clusters do not change. The extra cost is below 0.01 s. The thresholds were tuned on these same subsets, so the result still needs to be checked on unseen data.

See [outlier_pruning_test.ipynb](tests/outlier_pruning_test.ipynb) and [advanced_outlier_pruning_test.ipynb](tests/advanced_outlier_pruning_test.ipynb) for the unit tests and earlier experiments.

### 8.7 Error Analysis

Selected configuration: Top-10, 1024 px, `min_inliers = 15`, two-stage pruning. Sources: `experiments/error_analysis/*.csv`.

**Graph level**

| Subset | True Same-Scene Pairs | Missed by Retrieval | Rejected True Candidates | True Edges | False Edges | False Edge Rate |
|---|---:|---:|---:|---:|---:|---:|
| stairs | 631 | 407 | 91 | 133 | 80 | 37.56% |
| imc2023_haiper | 478 | 155 | 122 | 201 | 0 | 0.00% |
| noisy_subset | 1109 | 562 | 213 | 334 | 87 | 20.67% |

**Cluster level**

| Subset | True Scenes | Predicted Clusters | Split Scenes | Merged Clusters | Attached Outliers |
|---|---:|---:|---:|---:|---:|
| stairs | 2 | 6 | 2 | 4 | 0 |
| imc2023_haiper | 3 | 5 | 1 | 0 | 0 |
| noisy_subset | 5 | 17 | 3 | 2 | 0 |

**Visual examples**

| Case | Subset | Images | Same Scene | Verified Inliers |
|---|---|---|---|---:|
| False edge and scene merge | stairs | `stairs_split_1_1710453704934` – `stairs_split_2_1710453745156` | No | 207 |
| Missed by retrieval | imc2023_haiper | `fountain_image_116` – `fountain_image_082` | Yes | not matched |
| Rejected true candidate | imc2023_haiper | `fountain_image_056` – `fountain_image_166` | Yes | 14 |
| Outlier corrected by pruning | noisy_subset | Grand Place (Brussels) – Buckingham Palace | No (two outliers) | 66 |

![Visual error analysis](figures/visual_error_analysis.jpg)

**Discussion**

- **stairs:** retrieval loses 407 of 631 true pairs, and 37.56% of the remaining edges are false. The two staircases share almost identical steps and railings, so a wrong pair can have 207 inliers that all fit one epipolar geometry.
- **imc2023_haiper:** there are no false edges, so all errors are splits. True fountain pairs are lost either by retrieval (strong viewpoint change) or by the threshold (14 inliers, one below 15).
- **noisy_subset:** both problems appear, but no outlier stays attached. Two unrelated building facades with 66 inliers were grouped first and then separated by the pruning.

The remaining errors come from retrieval recall and repetitive structures, not from outliers.

### 8.8 Structure-from-Motion Experiments

#### 8.8.1 Preliminary PyCOLMAP Smoke Test

A preliminary SfM test was conducted on the `bike` scene
of the `imc2023_haiper` dataset to validate the
reconstruction infrastructure.

| Metric | Result |
|---|---|
| Total Images | 15 |
| Registered Images | 15 |
| Registration Rate | 100% |
| 3D Points | 1048 |
| Mean Track Length | 3.24905 |
| Mean Reprojection Error | 0.677317 px |

The test uses PyCOLMAP's built-in SIFT extraction and
exhaustive matching. It validates the SfM infrastructure
before integrating the custom matching pipeline.

See [pycolmap_smoke_test.ipynb](tests/pycolmap_smoke_test.ipynb)
for implementation details.

#### 8.8.2 Custom SfM Integration Test

The custom ALIKED + LightGlue matching pipeline was
successfully integrated with PyCOLMAP and tested on
the bike scene of the imc2023_haiper subset.

| Metric | SIFT Baseline | Custom SfM |
|---|---:|---:|
| Total Images | 15 | 15 |
| Registered Images | 15 | 13 |
| Registration Rate | 100% | 86.67% |
| 3D Points | 1048 | 901 |
| Mean Reprojection Error (px) | 0.6773 | 0.8837 |

All 13 recovered camera poses passed numerical and
rotation matrix validity checks.

Although the SIFT baseline performed better on this
scene, the experiment confirms that the custom matching
pipeline is compatible with PyCOLMAP reconstruction.

See [sfm_custom_matches_test.ipynb](tests/sfm_custom_matches_test.ipynb)
for implementation details and validation tests.

#### 8.8.3 Reconstruction of the Predicted Clusters

SfM was run with PyCOLMAP on every predicted cluster of the final configuration; single-image clusters were skipped. The ALIKED + LightGlue matches were imported into a COLMAP database, verified geometrically and reconstructed incrementally. Source: `experiments/sfm/sfm_reconstruction_results.csv`.

| Subset | Cluster | Images | Candidate Pairs | Registered | Registration Rate (%) | 3D Points | Mean Reprojection Error (px) | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stairs | 0 | 10 | 28 | 2 | 20.00 | 48 | 0.889 | 3.36 |
| stairs | 1 | 14 | 52 | 2 | 14.29 | 47 | 0.911 | 5.49 |
| stairs | 3 | 5 | 9 | 5 | 100.00 | 127 | 0.983 | 3.48 |
| stairs | 4 | 8 | 25 | 5 | 62.50 | 439 | 0.992 | 4.74 |
| stairs | 5 | 13 | 44 | 11 | 84.62 | 321 | 0.922 | 15.41 |
| imc2023_haiper | 0 | 15 | 86 | 12 | 80.00 | 913 | 0.874 | 14.89 |
| imc2023_haiper | 1 | 16 | 96 | 16 | 100.00 | 780 | 0.838 | 63.28 |
| imc2023_haiper | 2 | 7 | 18 | 7 | 100.00 | 1142 | 0.881 | 4.67 |
| imc2023_haiper | 3 | 10 | 32 | 10 | 100.00 | 2005 | 0.936 | 8.92 |
| imc2023_haiper | 4 | 6 | 12 | 6 | 100.00 | 721 | 0.873 | 3.76 |
| noisy_subset | 2 | 15 | 86 | 12 | 80.00 | 762 | 0.965 | 12.12 |
| noisy_subset | 3 | 16 | 96 | 16 | 100.00 | 650 | 0.907 | 80.61 |
| noisy_subset | 4 | 13 | 51 | 13 | 100.00 | 2265 | 0.877 | 8.88 |
| noisy_subset | 5 | 10 | 32 | 10 | 100.00 | 2003 | 0.936 | 7.80 |
| noisy_subset | 14 | 23 | 155 | 18 | 78.26 | 1170 | 1.036 | 197.86 |
| noisy_subset | 15 | 27 | 134 | 10 | 37.04 | 91 | 1.115 | 19.22 |

| Subset | SfM Jobs | Models Produced | Input Images | Registered Images | Registration Rate (%) |
|---|---:|---:|---:|---:|---:|
| stairs | 5 | 5 | 50 | 25 | 50.00 |
| imc2023_haiper | 5 | 5 | 54 | 51 | 94.44 |
| noisy_subset | 6 | 6 | 104 | 79 | 75.96 |

All 16 jobs produced a model and 155 of 208 images were registered. All 155 recovered poses passed the rotation-matrix and numerical validity checks.

#### 8.8.4 Camera Pose Accuracy

For each cluster, only images from its dominant ground-truth scene are compared with the ground truth; images of another scene would be in a different coordinate frame. The predicted camera centres are aligned to the ground truth with a Sim(3) (Umeyama) transform, and the centre error is normalised by the RMS radius of the ground-truth camera centres of that scene. Clusters with fewer than three comparable poses are skipped. Values are taken from the saved outputs of Section 11.3 of the notebook.

| Subset | Cluster | Dominant Scene | Registered | Evaluated | Median Normalised Centre Error (%) | Median Rotation Error (°) | Status |
|---|---:|---|---:|---:|---:|---:|---|
| stairs | 0 | stairs_split_1 | 2 | 0 | – | – | insufficient poses |
| stairs | 1 | stairs_split_1 | 2 | 0 | – | – | insufficient poses |
| stairs | 3 | stairs_split_2 | 5 | 4 | 87.56 | 108.02 | aligned |
| stairs | 4 | stairs_split_2 | 5 | 4 | 55.19 | 128.00 | aligned |
| stairs | 5 | stairs_split_2 | 11 | 9 | 73.14 | 162.78 | aligned |
| imc2023_haiper | 0 | bike | 12 | 12 | 28.40 | 13.47 | aligned |
| imc2023_haiper | 1 | chairs | 16 | 16 | 95.46 | 57.81 | aligned |
| imc2023_haiper | 2 | fountain | 7 | 7 | 0.13 | 0.12 | aligned |
| imc2023_haiper | 3 | fountain | 10 | 10 | 0.11 | 0.23 | aligned |
| imc2023_haiper | 4 | fountain | 6 | 6 | 0.16 | 0.25 | aligned |
| noisy_subset | 2 | bike | 12 | 12 | 64.53 | 127.90 | aligned |
| noisy_subset | 3 | chairs | 16 | 16 | 98.64 | 39.36 | aligned |
| noisy_subset | 4 | fountain | 13 | 13 | 0.14 | 0.14 | aligned |
| noisy_subset | 5 | fountain | 10 | 10 | 0.11 | 0.23 | aligned |
| noisy_subset | 14 | stairs_split_2 | 18 | 10 | 77.28 | 53.61 | aligned |
| noisy_subset | 15 | stairs_split_1 | 10 | 3 | 8.49 | 75.62 | aligned |

| Subset | Ground-Truth Inlier Images | Registered | Evaluated | Evaluation Coverage (%) | Median Normalised Centre Error (%) | Median Rotation Error (°) |
|---|---:|---:|---:|---:|---:|---:|
| stairs | 51 | 25 | 17 | 33.33 | 56.99 | 137.59 |
| imc2023_haiper | 54 | 51 | 51 | 94.44 | 6.99 | 13.40 |
| noisy_subset | 105 | 79 | 64 | 60.95 | 59.14 | 39.40 |

**Why fewer images are evaluated than registered.** On `stairs`, 5 of the 25 registered images belong to the other staircase, and clusters 0 and 1 are skipped because they have only 1 and 2 comparable poses (25 → 17). On `imc2023_haiper` every registered image is evaluated. On `noisy_subset`, 8 of the 18 registered images of cluster 14 and 7 of the 10 of cluster 15 come from another scene (79 → 64).

**Discussion**

- The four *fountain* clusters are almost perfect (median centre error ≤ 0.16%, rotation error ≤ 0.25°).
- *bike* and *chairs* are registered almost completely, but their poses are poor (median rotation errors from 13.5° to 127.9°). The *bike* cluster has the same 15 images in both subsets but gives very different errors (28.40% / 13.47° vs. 64.53% / 127.90°), so the reconstruction of these scenes is not stable between runs.
- The `stairs` clusters fail (rotation errors above 50°), which matches the scene mixing in 8.7. The low centre error of `noisy_subset` cluster 15 (8.49%) is based on only three aligned poses and says little.
- The subset medians mix very good and very poor clusters, so the per-cluster table is the better summary.

This is a local, alignment-based check and not the official Kaggle metric. The same correspondences are used for alignment and for measuring the error, so the numbers are optimistic.

See Section 11 of [assignment2_solution.ipynb](assignment2_solution.ipynb) for the reconstruction and evaluation code.

## 9. Repository Structure

```text
GROUP38_CENG313/
├── README.md                           # Group, members, competition, how to run, scores
├── requirements.txt                    # Python packages (pinned for Colab)
├── .gitignore                          # Excludes data/ and local artifacts
├── assignment1_eda_baseline.ipynb      # Assignment 1: EDA and baselines
├── assignment2_solution.ipynb          # Assignment 2: improved solution
├── kaggle_submission.ipynb            # Kaggle notebook used for the late submission
├── tests/
│   ├── advanced_outlier_pruning_test.ipynb # Real data pruning experiments
│   ├── sfm_custom_matches_test.ipynb       # Custom SfM integration tests
│   ├── outlier_pruning_test.ipynb          # Synthetic graph pruning tests
│   ├── pycolmap_smoke_test.ipynb           # Preliminary SfM infrastructure test
│   └── dinov2_embedding_test.ipynb         # Global retrieval unit and integration tests
│   ├── local_competition_evaluation.ipynb  # Local competition-style evaluation
├── src/
│   ├── __init__.py
│   ├── data.py                        # Data loading and preprocessing
│   ├── models.py                      # Feature matching and graph clustering
│   ├── retrieval.py                   # DINOv2 embeddings and top-k retrieval
│   ├── outliers.py                    # Two-stage graph-based outlier pruning
│   ├── sfm.py                         # SfM database, verification and reconstruction
│   ├── submission.py                  # Kaggle submission.csv: build and check
│   └── utils.py                       # Evaluation, comparison and plotting
├── figures/                           # Result plots of the final Colab run (used in this README)
├── data/                              # Not committed (Kaggle rules and file size)
└── submissions/                       # Kaggle submission score screenshots
```

The notebooks tell the story of the experiments; all reusable code is in `src/` and is imported by both notebooks.

## 10. Setup and How to Run

### 10.1 Environment

Both notebooks are designed for **Google Colab**; Assignment 2 should use a **GPU runtime**. For a local environment:

```bash
pip install -r requirements.txt
```

Pinned versions: `kornia==0.9.2` (ALIKED, LightGlue), `pycolmap==4.2.1`, `networkx==3.6.1`, `python-louvain==0.16`. OpenCV (`opencv-python>=4.8`) and PyTorch with CUDA are preinstalled on Colab and are not reinstalled.

**Data.** Download the competition data from Kaggle (the competition rules must be accepted first), for example with the Kaggle API:

```bash
kaggle competitions download -c image-matching-challenge-2025 -p data/
```

The notebooks expect `train_labels.csv` and `train/<dataset>/` image folders in `DATA_DIR` (default on Colab: `/content/drive/MyDrive/CENG313_Project/data`).

### 10.2 Assignment 1 Notebook

1. Open the [Assignment 1 notebook](assignment1_eda_baseline.ipynb) on GitHub, or open it in Google Colab.
2. Connect to a Google Colab runtime.
3. Make sure the training dataset is available in Google Drive at:

   ```text
   /content/drive/MyDrive/CENG313_Project/data
   ```

   The EDA section expects `train_labels.csv` and the selected training images in this location.

4. Mount Google Drive and run the EDA section.
5. For the baseline section, configure Kaggle API authentication using a Google Colab Secret named `KAGGLE_API_TOKEN`, and grant the notebook access to the secret.
6. Make sure your Kaggle account has access to the competition data.
7. Run the baseline setup and download cells, followed by the SIFT and ORB experiments.
8. Review the generated evaluation tables and comparison charts.

> **Note:** The notebook uses Google Drive data paths for the EDA and Kaggle downloads for the baseline experiments. Configure the required data and authentication before running the corresponding sections.

### 10.3 Assignment 2 Notebook

1. Open [`assignment2_solution.ipynb`](assignment2_solution.ipynb) in Google Colab and select a GPU runtime.
2. Run Section 1: it installs the pinned packages and verifies ALIKED and LightGlue on the GPU.
3. Make sure `DATA_DIR` contains `train_labels.csv` and the `train/` images. The `noisy_subset` split file is created by the notebook (Section 2.1).
4. Select *Runtime → Run all*. Result tables, figures and intermediate files are saved to `results/` and `experiments/` inside `DATA_DIR`. If `DATA_DIR` is read-only (for example a shared Drive folder with viewer rights), they are saved under `/content` instead, and the notebook still runs to the end.
5. If `train_labels.csv` is not found, the notebook runs in **smoke-test mode** on synthetic images with a CPU fallback matcher; these outputs only confirm that the code runs and are not results.


### 10.4 Kaggle Submission

The Kaggle notebook used for the late submission is
[`kaggle_submission.ipynb`](kaggle_submission.ipynb). The final submission pipeline is based on Section 12 of
`assignment2_solution.ipynb` and the reusable functions in
`src/submission.py`.

The Kaggle notebook uses the following input datasets:

| Dataset | Purpose |
|---|---|
| `group38-imc2025-assets` | Pretrained model weights, DINOv2 source files and offline package wheels |
| `group38-imc2025-py313-wheels` | Python 3.13-compatible PyCOLMAP and Kornia-rs wheels |
| `group38-imc2025-code` | Updated project source code, including the submission module |

**Execution steps:**

1. Create a Kaggle notebook linked to the Image Matching Challenge 2025 competition.
2. Attach the three required input datasets.
3. Select the GPU T4 x2 accelerator and disable internet access.
4. Install the required packages from the offline wheels.
5. Load DINOv2, ALIKED and LightGlue using the locally stored model weights.
6. Run image retrieval, local feature matching, geometric verification,
   graph clustering, outlier pruning and SfM reconstruction.
7. Generate and validate `/kaggle/working/submission.csv`.
8. Save the notebook using the Save & Run All option.
9. Submit the saved notebook version through the Late Submission option.

The submission pipeline preserves the required image IDs and CSV
column structure from the competition's sample submission file.


## 11. Progress Log

The log is derived from the commit history of this repository.

| Date | Member | Milestone |
|---|---|---|
| 2026-11-07 | Şeyma Nur Dağdelen | Repository created |
| 2026-11-09 | Şeyma Nur Dağdelen | Initial EDA and baseline analysis notebook |
| 2026-11-09 | Umida Salyyeva | Implemented the SIFT + FLANN and ORB + BFMatcher baselines with weighted Louvain clustering. |
| 2026-11-09 | Umida Salyyeva | Added the evaluation metrics, moved the reusable code into `src/` and wrote the initial README. |
| 2026-11-13 | Şeyma Nur Dağdelen | Assignment 1 notebook updated in Google Colab |
| 2026-12-16 | Umida Salyyeva | Aligned the repository with the course layout and set up the pinned Colab GPU environment. |
| 2026-12-16 | Umida Salyyeva | Evaluated the Assignment 1 baselines on the three validation subsets. |
| 2026-12-16 | Umida Salyyeva | Implemented ALIKED + LightGlue matching, MAGSAC++ verification and weighted adjacency clustering in `src/models.py`. |
| 2026-12-16 | Umida Salyyeva | Ran the main comparison (Assignment 1 vs. Assignment 2) and the `min_inliers` ablation. |
| 2026-12-17 | Şeyma Nur Dağdelen | Added build_noisy_subset and load_and_resize_image helper functions to src/data.py for outlier evaluation and aspect-ratio-preserving image resizing. |
| 2026-12-23 | Şeyma Nur Dağdelen | Aligned noisy subset labels with the shared data schema, generated noisy_subset.csv containing 115 images, and verified the availability of all image files. |
| 2026-12-25 | Şeyma Nur Dağdelen | Updated image resizing and integrated it with LocalFeatureMatcher. |
| 2026-12-25 | Şeyma Nur Dağdelen | Completed the preliminary PyCOLMAP smoke test on the bike scene with 100% image registration. |
| 2026-12-26 | Şeyma Nur Dağdelen | Implemented and tested DINOv2 global embeddings, cosine similarity, and top-k candidate pair generation in `src/retrieval.py`. |
| 2026-12-26 | Şeyma Nur Dağdelen | Integrated global retrieval into the Assignment 2 notebook and validated candidate pair generation on all three validation subsets. |
| 2026-12-26 | Şeyma Nur Dağdelen | Implemented and evaluated two-stage graph-based outlier pruning using cluster-level and node-level filtering in `src/outliers.py`. |
| 2026-12-26 | Şeyma Nur Dağdelen | Integrated outlier pruning into the Assignment 2 pipeline through the postprocess interface and verified the integration on all three validation subsets. |
| 2026-12-26 | Şeyma Nur Dağdelen | Implemented and validated custom ALIKED + LightGlue SfM integration, including COLMAP database creation, geometric verification, incremental reconstruction, and camera pose validation in `src/sfm.py`. |
| 2026-12-28 | Şeyma Nur Dağdelen | Completed DINOv2 Top-k ablation experiments on all three validation subsets, evaluated clustering quality and runtime, and selected k=10. |
| 2026-12-28 | Şeyma Nur Dağdelen | Completed 512 px vs. 1024 px resolution ablation on all three validation subsets and selected 1024 px based on clustering performance. |
| 2026-12-28 | Şeyma Nur Dağdelen | Completed the controlled before/after outlier pruning ablation on all three validation subsets using saved adjacency matrices, evaluated detection performance and runtime, and confirmed result consistency. |
| 2026-12-29 | Şeyma Nur Dağdelen | Completed graph-level, cluster-level, and visual error analysis on all three validation subsets and documented the remaining pipeline limitations. |
| 2026-12-29 | Şeyma Nur Dağdelen | Completed SfM reconstruction on predicted clusters across all three validation subsets, recovered 155 camera poses, and evaluated pose accuracy using Sim(3) alignment with ground-truth camera poses. |
| 2026-12-29 | Umida Salyyeva | Audited the repository, verified the executed notebook outputs, and finalized the README result tables, figures and discussion. |
| 2026-12-29 | Umida Salyyeva | Implemented the Kaggle `submission.csv` export (notebook Section 12, `src/submission.py`) and checked the file format against the sample submission in a local run on synthetic images. |
| 2026-12-29 | Şeyma Nur Dağdelen | Prepared offline Kaggle assets, pretrained model weights and Python 3.13-compatible package wheels. |
| 2026-12-29 | Şeyma Nur Dağdelen | Adapted the submission pipeline to the Kaggle environment and successfully generated submission.csv. |
| 2026-12-30 | Şeyma Nur Dağdelen | Reviewed the first late submission attempt, investigated the scoring error and documented the submission workflow. |
| 2026-12-30 | Şeyma Nur Dağdelen | Kaggle late submissions attempted; scoring errors documented. |
| 2026-12-30 | Şeyma Nur Dağdelen | Local competition-style evaluation completed (score: 0.1176); results, notebook and screenshot added to the repository. |
| 2026-12-30 | Both | Final run on Colab; result tables, figures and discussion added to the README and the notebook |


## 12. Kaggle Submission History

The final Assignment 2 pipeline was adapted to the Kaggle
environment and executed using a GPU T4 x2 accelerator
with internet access disabled.

### 12.1 Submission Validation

The initial notebook execution successfully generated the
submission.csv file.

| Validation Item | Result |
|---|---|
| Sample submission rows | 1945 |
| Datasets in sample submission | 13 |
| Images available during the test run | 73 |
| Duplicate dataset/image pairs | 0 |
| CSV generation | Successful |
| Kaggle notebook execution | Successful |

Only the images accessible during the notebook test run
were processed. This run was performed to validate the
pipeline execution and submission file structure, not to
measure the official competition score.

### 12.2 Competition Submission Results

| Notebook Version | Submission Status | Public Score | Private Score |
|---|---|---|---|
| Version 1 | Submission Scoring Error (after deadline) | N/A | N/A |
| Version 2 | Submission Scoring Error (after deadline) | N/A | N/A |

Although the notebook execution completed successfully and
the submission file was generated, the first and second late submission
encountered a scoring error during the Kaggle evaluation stage.

The exact cause of the scoring error was not provided by Kaggle.
Therefore, no official competition score is currently available.

The experimental results presented in Section 8 are based on
the local validation subsets and should not be interpreted
as official Kaggle leaderboard scores.


### 12.3 Submission Screenshot

![First late submission attempt](submissions/kaggle_submission_v1_error.png.webp)


### 12.4 Local Competition-Style Evaluation

Since the Kaggle late submissions returned scoring errors,
an alternative local evaluation was performed using the
saved SfM reconstructions, ground-truth camera poses,
and scene-specific competition thresholds.

The evaluation approximates the competition metric by
combining camera-center mAA and clustering precision
using their harmonic mean.

| Subset | Images | Registered | mAA | Clustering Precision | Local Score |
|---|---:|---:|---:|---:|---:|
| stairs | 51 | 22 | 0.0000 | 0.9259 | 0.0000 |
| imc2023_haiper | 54 | 45 | 0.1333 | 1.0000 | 0.2353 |
| noisy_subset | 115 | 73 | 0.1019 | 0.7660 | 0.1798 |

The local competition-style evaluation uses the saved
reconstructions from an earlier SfM run with 140 registered
camera poses, whereas Section 8.8.3 reports the final
Colab run with 155 registered camera poses.

**Mean Clean-Subset Local Score: 0.1176**

The imc2023_haiper subset achieved the highest local score.
The stairs subset remained challenging, particularly
in camera pose estimation.

The noisy subset was evaluated separately because it
contains images from both original validation subsets.

These results represent an approximate local validation
metric, not an official Kaggle leaderboard score.
The validation subsets were also used during development
and therefore do not constitute an independent held-out
test set.

[Local Evaluation Notebook](tests/local_competition_evaluation.ipynb)

![Local Evaluation Results](submissions/local_evaluation_results.png)
