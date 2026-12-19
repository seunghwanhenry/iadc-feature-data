# iadc-feature-data

Code for *Imageless defect classification for semiconductor manufacturing from inspection tool feature data with selective SEM review* (Kim, Song & Baek; Scientific Reports, submission 4f0a4235).

* `revision1/` — the revised analysis: the code and the aggregated results (`rev1_results/`) from which the performance tables and the data figures (Figs. 2 and 3; Supplementary Figs. S4, S7 and S12) are generated. The flow charts, the SEM images and Supplementary Fig. S5 (per-class counts, which need the defect-level data) were prepared separately. Repeating the model training requires the defect-level data.
* `submission/` — the code of the original submission (random 70/30 defect-level splits, 30 variables including the wafer slot number, min–max scaling), kept for reference. The revision replaces it.

## Requirements
Python 3.13 and the packages in `requirements.txt` (`pip install -r requirements.txt`). Run the scripts one at a time: XGBoost and LightGBM both use OpenMP threads, and two runs in parallel on a small machine slow each other down sharply.

## Data
The inspection tool feature data (`SAMPLE_Total.csv`) are not distributed because of a confidentiality agreement with the manufacturer; they are available from the corresponding author on reasonable request. Set `IADC_DATA=/path/to/SAMPLE_Total.csv`.

## Revision 1: steps (from `revision1/`; per-fold predictions are cached in `../.cache/rev1/`, and every step resumes where it stopped)
1. `python code_rev1/run_rev1.py` — reconstructs wafers (slot number `Col60` + record order within each inspection step) and lot proxies; builds the fold assignments (wafer-grouped, lot-proxy-grouped, random, leave-one-step-out); trains every configuration once on every fold (one-step RF/NN/OVA, XGBoost, LightGBM, cost-sensitive RF, SMOTE+RF, three-step cascades with hard and soft routing, two-step cascade, PCA variants, resampling variants, importance-ranked subsets, SelectFromModel, LDA, PLS, isolation forest, permutation importance) and saves the prediction and confidence of every test defect, including defects of the 54 classes not used for training. About 1.5 h on two CPU cores.
2. `python code_rev1/run_rev1_probs.py` — re-fits XGBoost, RF and the two cascades on the wafer folds with the same seeds (it checks that the predictions are identical) and saves class and stage probabilities; trains the 16-class "other" model and the models with the inspection step as input.
3. `python code_rev1/run_rev1_nested.py` — nested calibration of the review thresholds: for each pair of wafer folds {a, b}, trains XGBoost, RF, the two cascades, the isolation forest and the two "other" models on the remaining three folds (seed 100 + 10a + b) and saves their confidences on folds a and b. The threshold of outer test fold k is then set from the inner validation folds j != k, scored by the model trained without j and k, so that no model trained on fold k contributes. About 20 min.
4. `python code_rev1/aggregate_rev1.py` and `python code_rev1/aggregate_rev1_probs.py` — compute every table into `rev1_results/summary.json` and `rev1_results/summary_probs.json` (rarity weights are computed from the training folds of each test fold).
5. `python code_rev1/figures_rev1.py` — draws the data figures into `rev1_figs/`.
6. `IADC_TEMPLATES=templates python code_rev1/build_ms.py` — fills the manuscript and supplementary templates in `templates/` with the numbers and tables from `rev1_results/` (output in `manuscript_rev1/`) and logs each number it wrote. `code_rev1/resolve_refs.py` replaces the cross-references to the Supplementary Information by their numbers so that the submitted `main.tex` compiles on its own.

`rev1_results/summary.json` and `summary_probs.json` produced for the revised manuscript are included (aggregated metrics only; no defect-level data), so steps 5–6 run without the data.

## Class mapping (manuscript class <- operator code)
1<-9 (false); 2<-45, 3<-75, 4<-70, 5<-65, 6<-77 (scratch); 7<-21, 8<-28, 9<-78, 10<-82, 11<-23 (bridge); 12<-104, 13<-74 (pattern bad); 14<-33 (void); 15<-22 (ring-shaped particle). All other codes form the 54 classes not used for training; three of them (codes 99, 112 and 12) also have more than 500 defects.

Variables var1-var29 correspond to raw columns Col3, Col4, Col5, Col6, Col9, Col11-Col18, Col20-Col22, Col26-Col28, Col46, Col49, Col51-Col54, Col56-Col59, in that order. `Col60` (var30 in the submission) is the wafer slot number; it is used only to reconstruct wafers and is not a classifier input.

## Citation
Please cite the article and this archived code: Kim, B., Song, S. & Baek, J.-G. Code for: Imageless defect classification for semiconductor manufacturing from inspection tool feature data with selective SEM review. Zenodo, https://doi.org/10.5281/zenodo.25418754 (2026).

## License
MIT
