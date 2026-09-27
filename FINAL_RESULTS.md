# Final experimental results (end-to-end, stratified 70/30 split, 5 repeats)

## Table A. Overall performance, WITHOUT PCA (30 normalized variables) — new default

| Model | Weighted precision | Weighted F1 | Accuracy | Minority-class F1 (mean, classes 2–13) | Macro F1 |
|---|---|---|---|---|---|
| One-step random forest | 0.868 ± 0.002 | 0.865 ± 0.001 | 0.878 ± 0.001 | 0.533 ± 0.007 | 0.562 |
| One-step XGBoost | 0.876 ± 0.002 | 0.877 ± 0.002 | 0.885 ± 0.002 | 0.570 ± 0.006 | 0.598 |
| Three-step cascade (no resampling) | 0.880 ± 0.002 | 0.873 ± 0.002 | 0.879 ± 0.002 | 0.553 ± 0.006 | 0.577 |
| Three-step cascade + SMOTE/RO (TSCMC) | 0.880 ± 0.002 | 0.875 ± 0.002 | 0.875 ± 0.002 | 0.562 ± 0.005 | 0.590 |

## Table B. Overall performance, WITH PCA (95% variance, 15 components) — original setting

| Model | Weighted precision | Weighted F1 | Accuracy | Minority-class F1 | n reps |
|---|---|---|---|---|---|
| One-step single classifier, RF (OSSC-RF) | 0.819 ± 0.002 | 0.824 ± 0.002 | 0.844 ± 0.001 | 0.382 ± 0.006 | 5 |
| One-step single classifier, NN (OSSC-NN) | 0.824 ± 0.002 | 0.827 ± 0.002 | 0.846 ± 0.001 | 0.372 ± 0.008 | 5 |
| One-step OVA, RF (OSMC-RF) | 0.820 ± 0.002 | 0.824 ± 0.002 | 0.845 ± 0.001 | 0.379 ± 0.006 | 5 |
| One-step OVA, NN (OSMC-NN) | 0.815 ± 0.004 | 0.822 ± 0.001 | 0.845 ± 0.001 | 0.338 ± 0.016 | 5 |
| Three-step cascade, RF (TSCMC-RF) | 0.834 ± 0.001 | 0.829 ± 0.002 | 0.826 ± 0.002 | 0.414 ± 0.006 | 5 |
| Three-step cascade, NN (TSCMC-NN) | 0.830 ± 0.001 | 0.813 ± 0.002 | 0.804 ± 0.003 | 0.371 ± 0.004 | 5 |
| XGBoost (one-step) | 0.825 ± 0.002 | 0.830 ± 0.001 | 0.848 ± 0.001 | 0.400 ± 0.007 | 5 |
| LightGBM (one-step) | 0.822 ± 0.002 | 0.828 ± 0.001 | 0.846 ± 0.001 | 0.392 ± 0.004 | 5 |
| Cost-sensitive RF (one-step) | 0.816 ± 0.002 | 0.821 ± 0.001 | 0.843 ± 0.001 | 0.375 ± 0.003 | 5 |
| SMOTE + RF (one-step) | 0.828 ± 0.001 | 0.811 ± 0.002 | 0.797 ± 0.002 | 0.395 ± 0.004 | 4 |
| Cascade without resampling | 0.831 ± 0.002 | 0.830 ± 0.001 | 0.841 ± 0.001 | 0.399 ± 0.004 | 5 |
| Two-step (false/real + 14-class OVA) | 0.834 ± 0.001 | 0.829 ± 0.002 | 0.826 ± 0.002 | 0.417 ± 0.003 | 5 |

## Table C. Class-wise precision / F1, WITHOUT PCA (mean over 5 repeats)

| Cat | Class | Test n | RF prec | XGB prec | Cascade prec | TSCMC prec | RF F1 | XGB F1 | Cascade F1 | TSCMC F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 17,125 | 0.93 | 0.94 | 0.96 | 0.97 | 0.96 | 0.96 | 0.96 | 0.96 |
| 2 | 2 | 435 | 0.62 | 0.59 | 0.58 | 0.55 | 0.45 | 0.48 | 0.43 | 0.47 |
| 2 | 3 | 395 | 0.68 | 0.69 | 0.62 | 0.66 | 0.66 | 0.68 | 0.65 | 0.65 |
| 2 | 4 | 254 | 0.73 | 0.81 | 0.72 | 0.71 | 0.78 | 0.82 | 0.77 | 0.77 |
| 2 | 5 | 201 | 0.76 | 0.72 | 0.64 | 0.53 | 0.51 | 0.63 | 0.58 | 0.58 |
| 2 | 6 | 191 | 0.40 | 0.40 | 0.34 | 0.29 | 0.14 | 0.21 | 0.18 | 0.20 |
| 3 | 7 | 1,063 | 0.67 | 0.67 | 0.63 | 0.65 | 0.72 | 0.72 | 0.71 | 0.72 |
| 3 | 8 | 208 | 0.65 | 0.58 | 0.54 | 0.48 | 0.53 | 0.51 | 0.53 | 0.53 |
| 3 | 9 | 239 | 0.69 | 0.63 | 0.52 | 0.46 | 0.38 | 0.46 | 0.46 | 0.46 |
| 3 | 10 | 677 | 0.54 | 0.55 | 0.48 | 0.47 | 0.55 | 0.58 | 0.58 | 0.56 |
| 3 | 11 | 200 | 0.80 | 0.73 | 0.74 | 0.68 | 0.49 | 0.56 | 0.51 | 0.58 |
| 4 | 12 | 159 | 0.84 | 0.80 | 0.75 | 0.69 | 0.62 | 0.63 | 0.65 | 0.66 |
| 4 | 13 | 185 | 0.55 | 0.56 | 0.54 | 0.50 | 0.55 | 0.55 | 0.57 | 0.57 |
| 5 | 14 | 672 | 0.86 | 0.82 | 0.88 | 0.80 | 0.60 | 0.64 | 0.59 | 0.61 |
| 6 | 15 | 416 | 0.60 | 0.61 | 0.68 | 0.58 | 0.49 | 0.54 | 0.46 | 0.53 |

## Table D. Hierarchical evaluation, WITHOUT PCA (mean ± SD, 5 repeats)

| Model | False/real accuracy | False precision | False recall | Real precision | Real recall | Category accuracy | Category macro-F1 | Class accuracy | Class macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| One-step RF | 0.931 ± 0.001 | 0.929 ± 0.001 | 0.985 ± 0.001 | 0.940 ± 0.002 | 0.757 ± 0.004 | 0.892 ± 0.001 | 0.665 ± 0.004 | 0.878 ± 0.001 | 0.562 ± 0.005 |
| One-step XGBoost | 0.940 ± 0.001 | 0.942 ± 0.001 | 0.981 ± 0.001 | 0.930 ± 0.004 | 0.806 ± 0.002 | 0.899 ± 0.001 | 0.689 ± 0.007 | 0.885 ± 0.002 | 0.598 ± 0.006 |
| Cascade (no resampling) | 0.944 ± 0.002 | 0.958 ± 0.002 | 0.970 ± 0.001 | 0.899 ± 0.004 | 0.861 ± 0.005 | 0.898 ± 0.002 | 0.675 ± 0.005 | 0.879 ± 0.002 | 0.577 ± 0.005 |
| TSCMC | 0.942 ± 0.002 | 0.968 ± 0.001 | 0.956 ± 0.002 | 0.863 ± 0.005 | 0.898 ± 0.003 | 0.894 ± 0.002 | 0.688 ± 0.006 | 0.874 ± 0.002 | 0.590 ± 0.005 |
| TSCMC with PCA (original) | 0.909 ± 0.002 | 0.951 ± 0.001 | 0.929 ± 0.003 | 0.786 ± 0.006 | 0.846 ± 0.003 | 0.848 ± 0.002 | 0.577 ± 0.007 | 0.824 ± 0.002 | 0.457 ± 0.005 |

## Table E. Confidence-based selective SEM review (accuracy of automatically classified defects vs. fraction sent to SEM), WITHOUT PCA

| Model | auto 100% (SEM 0%) | auto 95% (SEM 5%) | auto 90% (SEM 10%) | auto 85% (SEM 15%) | auto 80% (SEM 20%) | auto 75% (SEM 25%) | auto 70% (SEM 30%) | auto 60% (SEM 40%) | auto 50% (SEM 50%) | Coverage reaching 0.93 |
|---|---|---|---|---|---|---|---|---|---|---|
| One-step RF | 0.878 | 0.906 | 0.929 | 0.950 | 0.966 | 0.978 | 0.986 | 0.993 | 0.996 | 0.89 ± 0.00 |
| One-step XGBoost | 0.885 | 0.912 | 0.935 | 0.955 | 0.970 | 0.981 | 0.988 | 0.994 | 0.996 | 0.91 ± 0.00 |
| Cascade (no resampling) | 0.879 | 0.907 | 0.929 | 0.948 | 0.965 | 0.979 | 0.986 | 0.993 | 0.996 | 0.89 ± 0.00 |
| TSCMC | 0.874 | 0.906 | 0.930 | 0.950 | 0.967 | 0.980 | 0.987 | 0.993 | 0.996 | 0.89 ± 0.00 |
| TSCMC with PCA | 0.824 | 0.857 | 0.888 | 0.915 | 0.937 | 0.954 | 0.967 | 0.984 | 0.991 | 0.81 ± 0.00 |

Category-level accuracy of auto-classified defects (XGBoost): 100%: 0.899, 95%: 0.922, 90%: 0.942, 85%: 0.959, 80%: 0.972, 75%: 0.982, 70%: 0.989, 60%: 0.994, 50%: 0.996
Fraction of deferred (sent-to-SEM) defects that are real defects (XGBoost): 95%: 0.85, 90%: 0.82, 85%: 0.79, 80%: 0.77, 75%: 0.73, 70%: 0.67, 60%: 0.55, 50%: 0.45

## Table F. Permutation importance (accuracy drop) of the 30 inspection variables, one-step RF without PCA, repeat 0

| Rank | Variable (original column) | Permutation importance | Impurity importance |
|---|---|---|---|
| 1 | Col26 | 0.0427 ± 0.0003 | 0.056 |
| 2 | Col52 | 0.0271 ± 0.0004 | 0.038 |
| 3 | Col27 | 0.0250 ± 0.0009 | 0.030 |
| 4 | Col20 | 0.0209 ± 0.0005 | 0.072 |
| 5 | Col46 | 0.0154 ± 0.0005 | 0.045 |
| 6 | Col49 | 0.0139 ± 0.0006 | 0.042 |
| 7 | Col14 | 0.0135 ± 0.0002 | 0.075 |
| 8 | Col57 | 0.0129 ± 0.0003 | 0.035 |
| 9 | Col21 | 0.0123 ± 0.0007 | 0.060 |
| 10 | Col22 | 0.0111 ± 0.0005 | 0.061 |
| 11 | Col53 | 0.0086 ± 0.0006 | 0.042 |
| 12 | Col28 | 0.0056 ± 0.0005 | 0.047 |
| 13 | Col54 | 0.0050 ± 0.0004 | 0.038 |
| 14 | Col60 | 0.0047 ± 0.0005 | 0.031 |
| 15 | Col18 | 0.0047 ± 0.0003 | 0.049 |

Top-5 variables account for 55% of total permutation importance; top-10 for 82%.

## Confusion matrix, TSCMC without PCA, repeat 0 (rows = true class 1..15, cols = predicted)

```
16371    33    16     9    68    20   126    46    62   203    19    30    48    52    22
    7   169     7     3    20     4   207     4     0     0    12     0     0     2     0
   22     0   254    36     0    13     0     1     1     8     0     0    54     5     1
    3     0    18   221     0     1     0     4     0     1     0     0     0     6     0
    8    22     0     0   125     0    43     0     0     0     3     0     0     0     0
   26     0    27     5     0    28     1     6    10    42     0     2    29     5    10
   66    71     0     0    22     0   849     0     6    19    12    10     1     4     3
   17     0     5     6     0     4     0   122     3    45     0     2     0     3     1
   51     0     0     2     0     3     4     2   110    43     0     1     4     0    19
   52     1     4     4     0    11     0    51    18   465     0     1     0     5    65
    4    19     0     0     5     0    73     0     0     0    99     0     0     0     0
   34     0     0     0     1     1     6     0     1     2     0    99     6     9     0
   23     0    10     0     0    11     1     1     6     0     0     3   128     2     0
  243     0    32    23     0    10     0    12     3    31     0     0     0   316     2
   30     1     1     0     0     4    12     6    30   144     0     2     0     0   186
```