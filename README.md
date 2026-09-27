# iadc-feature-data

Code for the manuscript *Imageless defect classification for semiconductor manufacturing from inspection tool feature data with selective SEM review* (Kim, Song & Baek). Reproduces every number in the paper.

## Requirements
Python 3.12. Install dependencies with
```
pip install -r requirements.txt
```

## Data
Place the inspection tool feature data as `SAMPLE_Total.csv` in this folder. The data are not distributed (confidentiality agreement with the manufacturer); they are available from the corresponding author on reasonable request.

## Steps
1. `python prep.py` — cleans the 60 raw variables to 30, maps the 15 majority classes, reports VIF and PCA, writes `X30.npy`, `y.npy`, `feat_cols.json`.
2. `python run_exp.py` — main experiment: 16 configurations x 5 stratified 70/30 splits (one-step RF/NN/OVA, XGBoost, LightGBM, cost-sensitive RF, SMOTE+RF, three-step cascade with/without resampling, two-step cascade; with and without PCA). Results are cached per model in `results.json`; re-run to resume. Optional `BUDGET=<seconds>` stops after a time budget.
3. `python run_pass2.py` — hierarchical metrics (false/real, category, class), confidence-based selective SEM review curves, permutation importance -> `results2.json`.
4. `python aggregate.py` — builds all tables (mean +/- SD) into `FINAL_RESULTS.md`.

`results.json`, `results2.json` and `FINAL_RESULTS.md` produced for the manuscript are included.

## Class mapping (manuscript class <- operator code)
1<-9 (false); 2<-45, 3<-75, 4<-70, 5<-65, 6<-77 (scratch); 7<-21, 8<-28, 9<-78, 10<-82, 11<-23 (bridge); 12<-104, 13<-74 (pattern bad); 14<-33 (void); 15<-22 (ring-shaped particle).

Variables var1-var30 correspond to raw columns Col3, Col4, Col5, Col6, Col9, Col11-Col18, Col20-Col22, Col26-Col28, Col46, Col49, Col51-Col54, Col56-Col60, in that order.

## License
MIT
