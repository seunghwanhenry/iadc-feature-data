import json, numpy as np
r = json.load(open('./results.json')); r2 = json.load(open('./results2.json'))
feat = json.load(open('./feat_cols.json'))
reps = ['0', '1', '2', '3', '4']
def agg(name, key):
    vals = [r[k][name][key] for k in reps if name in r[k] and 'skipped' not in r[k][name]]
    return np.mean(vals, axis=0), np.std(vals, axis=0), len(vals)
def fmt(m, s): return f'{m:.3f} ± {s:.3f}'

out = []
out.append('# Final experimental results (end-to-end, stratified 70/30 split, 5 repeats)\n')
out.append('## Table A. Overall performance, WITHOUT PCA (30 normalized variables) — new default\n')
out.append('| Model | Weighted precision | Weighted F1 | Accuracy | Minority-class F1 (mean, classes 2–13) | Macro F1 |')
out.append('|---|---|---|---|---|---|')
NAMES_NOPCA = [('OSSC-noPCA', 'One-step random forest'), ('XGB-noPCA', 'One-step XGBoost'), ('CASC-noRS-noPCA', 'Three-step cascade (no resampling)'), ('TSCMC-noPCA', 'Three-step cascade + SMOTE/RO (TSCMC)')]
for key, label in NAMES_NOPCA:
    mp, sp, n = agg(key, 'wprec'); mf, sf, _ = agg(key, 'wf1'); ma, sa, _ = agg(key, 'acc'); mm, sm, _ = agg(key, 'minor_f1')
    f1s, _, _ = agg(key, 'f1'); macro = np.mean(f1s)
    out.append(f'| {label} | {fmt(mp, sp)} | {fmt(mf, sf)} | {fmt(ma, sa)} | {fmt(mm, sm)} | {macro:.3f} |')
out.append('\n## Table B. Overall performance, WITH PCA (95% variance, 15 components) — original setting\n')
out.append('| Model | Weighted precision | Weighted F1 | Accuracy | Minority-class F1 | n reps |')
out.append('|---|---|---|---|---|---|')
NAMES_PCA = [('OSSC-RF', 'One-step single classifier, RF (OSSC-RF)'), ('OSSC-NN', 'One-step single classifier, NN (OSSC-NN)'), ('OSMC-RF', 'One-step OVA, RF (OSMC-RF)'), ('OSMC-NN', 'One-step OVA, NN (OSMC-NN)'),
             ('TSCMC-RF', 'Three-step cascade, RF (TSCMC-RF)'), ('TSCMC-NN', 'Three-step cascade, NN (TSCMC-NN)'), ('XGB', 'XGBoost (one-step)'), ('LGBM', 'LightGBM (one-step)'), ('CS-RF', 'Cost-sensitive RF (one-step)'), ('SMOTE-RF', 'SMOTE + RF (one-step)'),
             ('CASC-noRS', 'Cascade without resampling'), ('TWOSTEP-RF', 'Two-step (false/real + 14-class OVA)')]
for key, label in NAMES_PCA:
    mp, sp, n = agg(key, 'wprec'); mf, sf, _ = agg(key, 'wf1'); ma, sa, _ = agg(key, 'acc'); mm, sm, _ = agg(key, 'minor_f1')
    out.append(f'| {label} | {fmt(mp, sp)} | {fmt(mf, sf)} | {fmt(ma, sa)} | {fmt(mm, sm)} | {n} |')

# class-wise tables (no PCA): precision and F1 for OSSC-RF, XGB, CASC-noRS, TSCMC
out.append('\n## Table C. Class-wise precision / F1, WITHOUT PCA (mean over 5 repeats)\n')
out.append('| Cat | Class | Test n | RF prec | XGB prec | Cascade prec | TSCMC prec | RF F1 | XGB F1 | Cascade F1 | TSCMC F1 |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|')
CAT = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 3, 9: 3, 10: 3, 11: 3, 12: 4, 13: 4, 14: 5, 15: 6}
tc = r['0']['OSSC-noPCA']['test_count']
P = {k: agg(k, 'prec')[0] for k, _ in NAMES_NOPCA}; F = {k: agg(k, 'f1')[0] for k, _ in NAMES_NOPCA}
for c in range(1, 16):
    i = c - 1
    out.append(f'| {CAT[c]} | {c} | {tc[i]:,} | ' + ' | '.join(f'{P[k][i]:.2f}' for k, _ in NAMES_NOPCA) + ' | ' + ' | '.join(f'{F[k][i]:.2f}' for k, _ in NAMES_NOPCA) + ' |')

# hierarchical metrics
out.append('\n## Table D. Hierarchical evaluation, WITHOUT PCA (mean ± SD, 5 repeats)\n')
out.append('| Model | False/real accuracy | False precision | False recall | Real precision | Real recall | Category accuracy | Category macro-F1 | Class accuracy | Class macro-F1 |')
out.append('|---|---|---|---|---|---|---|---|---|---|')
def agg2(name, key):
    v = [r2[k][name]['hier'][key] for k in reps]; return np.mean(v), np.std(v)
for key, label in [('OSSC-RF', 'One-step RF'), ('XGB', 'One-step XGBoost'), ('CASC-noRS', 'Cascade (no resampling)'), ('TSCMC-RF', 'TSCMC'), ('TSCMC-RF-PCA', 'TSCMC with PCA (original)')]:
    cells = [fmt(*agg2(key, m)) for m in ['bin_acc', 'false_prec', 'false_rec', 'real_prec', 'real_rec', 'cat_acc', 'cat_macro_f1', 'cls_acc', 'cls_macro_f1']]
    out.append(f'| {label} | ' + ' | '.join(cells) + ' |')

# selective review
out.append('\n## Table E. Confidence-based selective SEM review (accuracy of automatically classified defects vs. fraction sent to SEM), WITHOUT PCA\n')
COVER = ['1.0', '0.95', '0.9', '0.85', '0.8', '0.75', '0.7', '0.6', '0.5']
out.append('| Model | ' + ' | '.join(f'auto {float(c)*100:.0f}% (SEM {100-float(c)*100:.0f}%)' for c in COVER) + ' | Coverage reaching 0.93 |')
out.append('|---|' + '---|' * (len(COVER) + 1))
for key, label in [('OSSC-RF', 'One-step RF'), ('XGB', 'One-step XGBoost'), ('CASC-noRS', 'Cascade (no resampling)'), ('TSCMC-RF', 'TSCMC'), ('TSCMC-RF-PCA', 'TSCMC with PCA')]:
    cells = []
    for c in COVER:
        v = [r2[k][key]['selective'][c]['acc_auto'] for k in reps]; cells.append(f'{np.mean(v):.3f}')
    cov = [r2[k][key]['selective']['coverage_at_0.93'] for k in reps]
    out.append(f'| {label} | ' + ' | '.join(cells) + f' | {np.mean(cov):.2f} ± {np.std(cov):.2f} |')
out.append('\nCategory-level accuracy of auto-classified defects (XGBoost): ' + ', '.join(f'{float(c)*100:.0f}%: {np.mean([r2[k]["XGB"]["selective"][c]["cat_acc_auto"] for k in reps]):.3f}' for c in COVER))
out.append('Fraction of deferred (sent-to-SEM) defects that are real defects (XGBoost): ' + ', '.join(f'{float(c)*100:.0f}%: {np.mean([r2[k]["XGB"]["selective"][c]["deferred_real_frac"] for k in reps]):.2f}' for c in COVER[1:]))

# feature importance
fi = r2['0']['featimp']; order = np.argsort(-np.array(fi['perm_mean']))
out.append('\n## Table F. Permutation importance (accuracy drop) of the 30 inspection variables, one-step RF without PCA, repeat 0\n')
out.append('| Rank | Variable (original column) | Permutation importance | Impurity importance |')
out.append('|---|---|---|---|')
for rank, i in enumerate(order[:15], 1):
    out.append(f'| {rank} | {fi["names"][i]} | {fi["perm_mean"][i]:.4f} ± {fi["perm_std"][i]:.4f} | {fi["impurity"][i]:.3f} |')
out.append(f'\nTop-5 variables account for {sum(fi["perm_mean"][i] for i in order[:5])/sum(max(x,0) for x in fi["perm_mean"])*100:.0f}% of total permutation importance; top-10 for {sum(fi["perm_mean"][i] for i in order[:10])/sum(max(x,0) for x in fi["perm_mean"])*100:.0f}%.')
# confusion matrix TSCMC-noPCA rep0
cm = np.array(next(r[k]['TSCMC-noPCA']['cm'] for k in reps if 'cm' in r[k]['TSCMC-noPCA']))
out.append('\n## Confusion matrix, TSCMC without PCA, repeat 0 (rows = true class 1..15, cols = predicted)\n')
out.append('```\n' + '\n'.join(' '.join(f'{v:5d}' for v in row) for row in cm) + '\n```')
open('./FINAL_RESULTS.md', 'w').write('\n'.join(out))
print('\n'.join(out))
