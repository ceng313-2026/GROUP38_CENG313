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
| Şeyma Nur Dağdelen | 24118080036 | [@seyma26n](https://github.com/seyma26n) | Exploratory Data Analysis (EDA) |
| Umida Salyyeva | 23118080411 | [@Umida0105](https://github.com/Umida0105) | Baseline Models and Evaluation |

## 3. Dataset Summary

We use the training data of the Image Matching Challenge 2025, which contains images of several datasets with scene labels and camera poses (rotation matrices and translation vectors). The data is not stored in this repository (Kaggle rules and file size); see [Section 10](#10-setup-and-how-to-run).

The experiments use three validation subsets:

| Subset | Images | Ground-Truth Scenes | Purpose |
|---|---:|---:|---|
| `stairs` | 51 | 2 | Repetitive structures |
| `imc2023_haiper` | 54 | 3 | Visually similar scenes |
| `noisy_subset` | 115 | 5 (+10 outliers) | `stairs` + `imc2023_haiper` + unrelated outlier images |

> **Note:** Ground-truth scene labels are used **only** to evaluate the predicted clusters. They are never provided to the clustering algorithms.

<!-- PLACEHOLDER (Şeyma Nur Dağdelen): dataset summary and noisy_subset construction. -->
> **Placeholder — Dataset summary and `noisy_subset` construction (Şeyma Nur Dağdelen).** Description of the `noisy_subset` (selected outlier images, random seed, split file) and the final image and scene counts.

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
  -> SfM data preparation and COLMAP database integration      src/sfm.py
  -> Geometric verification and incremental reconstruction    src/sfm.py
  -> Predicted-cluster reconstruction and pose evaluation    [validated]
  -> Kaggle submission and final end-to-end validation       [pending]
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

Final numbers are filled in after the run of [`assignment2_solution.ipynb`](assignment2_solution.ipynb) on the real data with the ALIKED + LightGlue backend on a Colab GPU (`min_inliers = 15`).

| Subset | Pipeline | ARI | Precision | Recall | Pairwise F1 | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|
| stairs | A1: SIFT + FLANN → Louvain | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| stairs | A2: Top-k + ALIKED + LightGlue + MAGSAC → Louvain | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| imc2023_haiper | A1: SIFT + FLANN → Louvain | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| imc2023_haiper | A2: Top-k + ALIKED + LightGlue + MAGSAC → Louvain | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| noisy_subset | A1: SIFT + FLANN → Louvain | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| noisy_subset | A2: Top-k + ALIKED + LightGlue + MAGSAC → Louvain | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |

### 8.3 Ablation: `min_inliers` Threshold

Effect of the minimum number of verified inliers per graph edge. *False edges* connect images of different scenes; *merged clusters* contain two or more real scenes.

| Subset | `min_inliers` | Clusters | False Edges | Merged Clusters | ARI | Pairwise F1 |
|---|---:|---:|---:|---:|---:|---:|
| stairs | 15 / 25 / 40 | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| imc2023_haiper | 15 / 25 / 40 | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
| noisy_subset | 15 / 25 / 40 | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |

**Selected threshold:** *Placeholder* (the value with the highest ARI and pairwise F1; the lower value is preferred on ties).

<!-- PLACEHOLDER (Şeyma Nur Dağdelen): resolution ablation, error analysis and SfM results. -->
### 8.4 DINOv2 Global Retrieval and Top-k Ablation

#### DINOv2 Global Retrieval Experiment

DINOv2 (ViT-S/14) was used to extract 384-dimensional
L2-normalized global image embeddings. Pairwise cosine
similarities were computed, and the top-k most similar
images were selected to generate candidate pairs.

The retrieval pipeline was integrated into Section 4
of the Assignment 2 notebook and evaluated on all three
validation subsets using k=10.

| Subset | Images | All Pairs | Candidate Pairs | Reduction (%) |
|---|---:|---:|---:|---:|
| stairs | 51 | 1275 | 381 | 70.12 |
| imc2023_haiper | 54 | 1431 | 326 | 77.22 |
| noisy_subset | 115 | 6555 | 792 | 87.92 |

An additional retrieval quality test was conducted on
the imc2023_haiper subset:

| Metric | Result |
|---|---:|
| Total same-scene pairs | 478 |
| Selected same-scene pairs | 323 |
| Candidate precision | 0.9908 |
| Candidate recall | 0.6757 |

The retrieval stage successfully reduced the number of
candidate pairs while maintaining high candidate precision
on imc2023_haiper. Self-pairs and duplicate pairs were
excluded during candidate generation.

See [dinov2_embedding_test.ipynb](dinov2_embedding_test.ipynb)
for individual and combined retrieval tests.


#### DINOv2 Top-k Ablation Study

The effect of candidate pair selection was evaluated using
k = 5, 10, and 20, alongside exhaustive matching (All pairs).
All experiments were conducted on a Tesla T4 GPU with
1024 px image resolution, 2048 maximum keypoints,
min_inliers = 15, and two-stage outlier pruning enabled.

| Subset | Method | Candidate Pairs | ARI | Pairwise F1 | Total Runtime (s) |
|---|---|---:|---:|---:|---:|
| stairs | Top-5 | 194 | 0.1829 | 0.3529 | 44.71 |
| stairs | Top-10 | 381 | 0.2313 | 0.4485 | 50.75 |
| stairs | Top-20 | 712 | 0.0488 | 0.3439 | 60.75 |
| stairs | All pairs | 1275 | 0.0873 | 0.3988 | 43.33 |
| imc2023_haiper | Top-5 | 177 | 0.5936 | 0.6868 | 63.16 |
| imc2023_haiper | Top-10 | 326 | 0.7032 | 0.7806 | 68.15 |
| imc2023_haiper | Top-20 | 605 | 0.5588 | 0.6743 | 82.66 |
| imc2023_haiper | All pairs | 1431 | 0.2899 | 0.4758 | 71.93 |
| noisy_subset | Top-5 | 408 | 0.5425 | 0.6051 | 50.47 |
| noisy_subset | Top-10 | 792 | 0.5555 | 0.6249 | 65.31 |
| noisy_subset | Top-20 | 1501 | 0.4654 | 0.5590 | 89.95 |
| noisy_subset | All pairs | 6555 | 0.4101 | 0.5205 | 204.86 |

**Discussion**

- Top-10 achieved the highest ARI and Pairwise F1 across
  all three validation subsets.
- On noisy_subset, Top-10 reduced the candidate pair count
  by 87.92% and total runtime by 68.12%.
- On stairs, the retrieval overhead exceeded the time saved
  during local matching.
- Based on these validation results, k=10 was retained.

Runtime includes global retrieval, local matching,
geometric verification, clustering, and outlier pruning,
but excludes model loading. Results are based on single
runs on partially overlapping validation subsets.

See [assignment2_solution.ipynb](assignment2_solution.ipynb)
for detailed retrieval metrics and comparison figures.

### 8.5  Image Resolution Ablation (512 px vs. 1024 px)

The effect of image resolution on clustering performance
was evaluated using maximum image sizes of 512 px and
1024 px while preserving the original aspect ratio.

Top-10 candidate pairs, ALIKED, LightGlue, MAGSAC++,
min_inliers = 15, and two-stage outlier pruning were kept
fixed across all experiments.

| Subset | Resolution | ARI | Pairwise F1 | Runtime (s) |
|---|---:|---:|---:|---:|
| stairs | 512 | -0.0013 | 0.1503 | 15.95 |
| stairs | 1024 | 0.2313 | 0.4485 | 17.81 |
| imc2023_haiper | 512 | 0.4590 | 0.5602 | 20.17 |
| imc2023_haiper | 1024 | 0.7032 | 0.7806 | 27.72 |
| noisy_subset | 512 | 0.4430 | 0.5196 | 37.47 |
| noisy_subset | 1024 | 0.5555 | 0.6249 | 46.29 |

**Discussion**

- The 1024 px setting achieved higher ARI and Pairwise F1
  across all three validation subsets.
- The 512 px setting reduced runtime but increased
  scene fragmentation.
- Based on these results, 1024 px was retained for
  subsequent experiments.

Runtime includes local matching, geometric verification,
clustering and outlier pruning, but excludes global
retrieval, model loading and warm-up.

See Section 9 of
[assignment2_solution.ipynb](assignment2_solution.ipynb)
for detailed results and comparison figures.


### 8.6 Two-Stage Outlier Detection and Pruning

A two-stage graph-based outlier pruning method was implemented
to improve the clustering results after weighted Louvain community detection.

- **Cluster-level pruning:** Detects weak clusters using median and
  maximum edge weights.
- **Node-level pruning:** Detects weakly connected images using
  node degree, weighted degree, and strongest edge weight.

Rejected images are represented as singleton clusters without
removing them from the original graph.

The method was evaluated on the noisy_subset containing
115 images and 10 ground-truth outliers.

| Method | Clusters | ARI | Precision | Recall | Pairwise F1 | Detected Outliers | Attached Outliers | False Outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Before Pruning | 12 | 0.5494 | 0.6660 | 0.5807 | 0.6204 | 4 | 6 | 1 |
| Node-level Pruning | 12 | 0.5494 | 0.6660 | 0.5807 | 0.6204 | 4 | 6 | 1 |
| Cluster-level Pruning | 17 | 0.5555 | 0.6765 | 0.5807 | 0.6249 | 10 | 0 | 1 |
| Two-stage Pruning | 17 | 0.5555 | 0.6765 | 0.5807 | 0.6249 | 10 | 0 | 1 |

The two-stage method increased outlier detection recall from 40%
to 100% on noisy_subset without introducing additional false outlier
predictions or reducing pairwise recall.

Additional validation was performed on the clean subsets:

| Subset | ARI Before | ARI After | F1 Before | F1 After |
|---|---:|---:|---:|---:|
| stairs | 0.2313 | 0.2313 | 0.4485 | 0.4485 |
| imc2023_haiper | 0.7032 | 0.7032 | 0.7806 | 0.7806 |

The method preserved the clustering results on both clean subsets
and was successfully integrated into the Assignment 2 notebook
through the optional postprocess interface.

These results are preliminary. Thresholds were developed using
the validation subsets, and independent validation is required
to assess generalization.

See [outlier_pruning_test.ipynb](outlier_pruning_test.ipynb)
and [advanced_outlier_pruning_test.ipynb](advanced_outlier_pruning_test.ipynb)
for implementation tests and detailed experiments.


#### Controlled Before/After Pruning Ablation

A controlled ablation study was conducted on all three validation subsets using Top-10 candidate pairs, a maximum image size of 1024 px, and min_inliers = 15.

The previously saved weighted adjacency matrices were reused to isolate the effect of outlier pruning without repeating feature extraction, matching, or geometric verification.

| Subset | Clusters Before | Clusters After | False Outliers Before | False Outliers After | Pruning Time (s) |
|---|---:|---:|---:|---:|---:|
| stairs | 6 | 6 | 1 | 1 | 0.0040 |
| imc2023_haiper | 5 | 5 | 0 | 0 | 0.0038 |
| noisy_subset | 12 | 17 | 1 | 1 | 0.0084 |

**Discussion**

- Outlier pruning preserved clustering performance on both clean subsets.
- On noisy_subset, all 10 ground-truth outliers were detected without increasing the number of false outliers.
- All images were preserved without duplicate cluster assignments.
- The additional pruning runtime was below 0.01 seconds on all three subsets in a Colab CPU runtime.
- All final cluster partitions matched the previously saved 1024 px experiment results.

Based on these validation results, two-stage outlier pruning was retained in the final pipeline.

See Section 9.1 of [assignment2_solution.ipynb](assignment2_solution.ipynb) for the controlled ablation experiment and comparison figures.


### 8.7 Error Analysis

Error analysis was conducted on all three validation subsets using the selected configuration: Top-10 retrieval, 1024 px maximum image size, min_inliers = 15, and two-stage outlier pruning.

Previously saved candidate pair statistics, adjacency matrices, and cluster assignments were used without repeating feature extraction or matching.

#### Graph-Level Error Analysis

| Subset | True Same-Scene Pairs | Missed by Retrieval | Rejected True Candidates | True Edges | False Edges | False Edge Rate |
|---|---:|---:|---:|---:|---:|---:|
| stairs | 631 | 407 | 91 | 133 | 80 | 37.56% |
| imc2023_haiper | 478 | 155 | 122 | 201 | 0 | 0.00% |
| noisy_subset | 1109 | 562 | 213 | 334 | 87 | 20.67% |

#### Cluster-Level Error Analysis

| Subset | True Scenes | Predicted Clusters | Split Scenes | Merged Clusters | Attached Outliers |
|---|---:|---:|---:|---:|---:|
| stairs | 2 | 6 | 2 | 4 | 0 |
| imc2023_haiper | 3 | 5 | 1 | 0 | 0 |
| noisy_subset | 5 | 17 | 3 | 2 | 0 |

#### Visual Error Analysis

Four representative image pairs were examined:

- **False Edge and Scene Merge:** Two images from different staircase scenes produced 207 verified inliers. Repetitive structures and high visual similarity likely contributed to the incorrect connection.
- **Missed by Retrieval:** Two images from the same fountain scene were not selected as candidate pairs, potentially due to viewpoint and framing differences.
- **Rejected True Candidate:** A same-scene fountain image pair produced 14 verified inliers and was rejected because it did not reach the minimum threshold of 15.
- **Outlier Corrected by Pruning:** Two unrelated architectural images produced 66 inliers and were initially grouped together. Two-stage pruning successfully separated them into singleton clusters.

#### Discussion

The stairs subset remains challenging due to repetitive architectural patterns and false cross-scene connections. The imc2023_haiper subset contains no false edges, but missing connections still result in scene fragmentation.

Although two-stage outlier pruning successfully isolated all 10 ground-truth outliers in noisy_subset, scene merging and fragmentation errors remain.

These findings highlight the remaining limitations of the current pipeline on the selected validation subsets.

See Section 10 of [assignment2_solution.ipynb](assignment2_solution.ipynb) for detailed tables and visual error examples.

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
| 3D Points | 1046 |
| Mean Track Length | 3.25048 |
| Mean Reprojection Error | 0.680491 px |

The test uses PyCOLMAP's built-in SIFT extraction and
exhaustive matching. It validates the SfM infrastructure
before integrating the custom matching pipeline.

See [pycolmap_smoke_test.ipynb](pycolmap_smoke_test.ipynb)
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
Further performance optimization and camera pose
accuracy evaluation will be conducted in later stages.

See [sfm_custom_matches_test.ipynb](sfm_custom_matches_test.ipynb)
for implementation details and validation tests.

#### 8.8.3 Final Camera Pose Evaluation

Structure-from-Motion was applied to the predicted clusters of all three validation subsets using Top-10 candidate retrieval, 1024 px image resolution, and two-stage outlier pruning.

Unlike the preliminary SfM experiments, reconstruction was performed on predicted clusters rather than ground-truth scenes. Singleton clusters were excluded from reconstruction.

#### SfM Reconstruction Results

| Subset | SfM Jobs | Successful Reconstructions | Input Images | Registered Images | Registration Rate (%) |
|---|---:|---:|---:|---:|---:|
| stairs | 5 | 4 | 50 | 22 | 44.00 |
| imc2023_haiper | 5 | 5 | 54 | 45 | 83.33 |
| noisy_subset | 6 | 6 | 104 | 73 | 70.19 |

Overall, 15 out of 16 reconstruction jobs produced a model, and camera poses were recovered for 140 images.

#### Camera Pose Accuracy Evaluation

Predicted camera centers were aligned with ground-truth camera centers using Umeyama similarity transformation (Sim(3)). Each eligible reconstruction was evaluated against its dominant ground-truth scene to avoid combining different scene coordinate systems.

The normalized center error was calculated relative to the RMS radius of the ground-truth camera centers of each scene.

| Subset | Ground-Truth Inlier Images | Evaluated Images | Evaluation Coverage (%) | Median Normalized Center Error (%) | Median Rotation Error (deg) |
|---|---:|---:|---:|---:|---:|
| stairs | 51 | 16 | 31.37 | 71.5642 | 114.7568 |
| imc2023_haiper | 54 | 45 | 83.33 | 0.2516 | 0.5241 |
| noisy_subset | 105 | 54 | 51.43 | 1.7121 | 1.2916 |

#### Discussion

- The imc2023_haiper subset achieved the highest evaluation coverage and the lowest median pose errors.
- The stairs subset remained challenging due to incorrect scene connections, limited image registration, and substantial camera pose errors.
- The noisy_subset achieved relatively low median pose errors, but only 51.43% of its ground-truth inlier images could be evaluated.
- Low median errors do not imply that all reconstructed clusters achieved accurate camera poses.

These results represent a local, alignment-based camera pose evaluation rather than the official Kaggle competition score. The evaluation is conditional on successful registration and alignment, and the same camera correspondences are used for alignment and error measurement.

See Section 11 of [assignment2_solution.ipynb](assignment2_solution.ipynb) for reconstruction, camera pose validation, and accuracy evaluation.



## 9. Repository Structure

```text
GROUP38_CENG313/
├── README.md                           # Group, members, competition, how to run, scores
├── requirements.txt                    # Python packages (pinned for Colab)
├── .gitignore                          # Excludes data/ and local artifacts
├── assignment1_eda_baseline.ipynb      # Assignment 1: EDA and baselines
├── assignment2_solution.ipynb          # Assignment 2: improved solution
├── dinov2_embedding_test.ipynb         # Global retrieval unit and integration tests
├── pycolmap_smoke_test.ipynb           # Preliminary SfM infrastructure test
├── outlier_pruning_test.ipynb          # Synthetic graph pruning tests
├── advanced_outlier_pruning_test.ipynb # Real data pruning experiments
├── sfm_custom_matches_test.ipynb       # Custom SfM integration tests
├── src/
│   ├── __init__.py
│   ├── data.py                        # Data loading and preprocessing
│   ├── models.py                      # Feature matching and graph clustering
│   ├── retrieval.py                   # DINOv2 embeddings and top-k retrieval
│   ├── outliers.py                    # Two-stage graph-based outlier pruning
│   └── utils.py                       # Evaluation, comparison and plotting
│   ├── sfm.py                       # SfM database, verification and reconstruction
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

Pinned versions: `kornia==0.9.2` (ALIKED, LightGlue), `pycolmap==4.2.1`, `opencv-python-headless==5.1.0.95`, `networkx==3.6.1`, `python-louvain==0.16`. On Colab, PyTorch with CUDA is preinstalled and is not reinstalled.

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
3. Make sure `DATA_DIR` contains the data and that the `noisy_subset` split file is available at `DATA_DIR/splits/noisy_subset.csv`.
4. Select *Runtime → Run all*. Result tables and figures are saved to `DATA_DIR/results/`.
5. If `train_labels.csv` is not found, the notebook runs in **smoke-test mode** on synthetic images with a CPU fallback matcher; these outputs only confirm that the code runs and are not results.

## 11. Progress Log

The log is derived from the commit history of this repository.

| Date | Member | Milestone |
|---|---|---|
| 2026-11-07 | Şeyma Nur Dağdelen | Repository created |
| 2026-11-09 | Şeyma Nur Dağdelen | Initial EDA and baseline analysis notebook |
| 2026-11-09 | Umida Salyyeva | SIFT and ORB baselines, evaluation, and README; reusable code moved to `src/` |
| 2026-11-13 | Şeyma Nur Dağdelen | Assignment 1 notebook updated in Google Colab |
| 2026-12-16 | Umida Salyyeva | Repository aligned with the course layout; baseline evaluation on three validation subsets; pinned Colab GPU setup |
| 2026-12-16 | Umida Salyyeva | ALIKED + LightGlue matching, MAGSAC++ verification, weighted adjacency clustering |
| 2026-12-16 | Umida Salyyeva | Main comparison (Assignment 1 vs. Assignment 2) and `min_inliers` ablation |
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
| 2026-12-28 | Şeyma Nur Dağdelen | Completed the controlled before/after outlier pruning ablation on all three validation subsets using saved adjacency matrices, evaluated detection performance and runtime, and confirmed result consistency.|
| 2026-12-29 | Şeyma Nur Dağdelen | Completed graph-level, cluster-level, and visual error analysis on all three validation subsets and documented the remaining pipeline limitations. |
| 2026-12-29 | Şeyma Nur Dağdelen | Completed SfM reconstruction on predicted clusters across all three validation subsets, recovered 140 camera poses, and evaluated pose accuracy using Sim(3) alignment with ground-truth camera poses. |
| *Placeholder* | Both | Final run on Colab, results tables, and Kaggle submission |

<!-- PLACEHOLDER (Şeyma Nur Dağdelen): Kaggle submission history. -->
## 12. Kaggle Submission History

> **Placeholder — Kaggle submission history (Şeyma Nur Dağdelen).** Screenshots of the submission scores are stored in [`submissions/`](submissions/).

| Date | Notebook / Method | Public Score | Private Score | Notes |
|---|---|---:|---:|---|
| *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* | *Placeholder* |
