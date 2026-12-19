"""Data figures of the revised manuscript, drawn from rev1_results/summary*.json (no defect-level data)."""
import os, json, numpy as np
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
RES = json.load(open('rev1_results/summary.json')); S = RES['schemes']
os.makedirs('rev1_figs', exist_ok=True)

# ---------------------------------------------------------------- Fig. 6: confusion matrices, TSCMC hard vs soft
# Shows: Fig. 6 confusion matrices: true class down, predicted class across, TSCMC hard (a) and soft (b) routing. Share of class 14, 9, 12 sent to class 1: 34, 21, 20% hard; 42, 44, 35% soft.
# Methods: fig_confusion.png
# 1. Wafer-grouped five-fold cross-validation; out-of-fold predictions of all five folds pooled (known-class defects only).
# 2. Three-step cascade (TSCMC, random-forest stages, SMOTE at step 1, random oversampling at steps 2-3).
# 3. Panel a: hard routing (step-1 threshold 0.5); panel b: soft routing (largest summed class probability).
# 4. Each row divided by the number of defects of that true class, in percent; values of 5% or more are printed.
# Changed: cell values printed as whole percentages so that neighbouring labels no longer collide.
fig, axs = plt.subplots(1, 2, figsize=(7.08, 3.7), gridspec_kw=dict(wspace=0.28))
for ax, key, L, title in [(axs[0], 'TSCMC', 'a', 'Hard routing'), (axs[1], 'TSCMC-soft', 'b', 'Soft routing')]:
    cm = np.array(RES['confusion'][key], float); cmn = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(100 * cmn, cmap='Blues', vmin=0, vmax=100)
    for i in range(15):
        for j in range(15):
            if cmn[i, j] >= 0.05:
                ax.text(j, i, f'{100 * cmn[i, j]:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if cmn[i, j] > 0.55 else 'black')
    ax.set_xticks(range(15)); ax.set_xticklabels(range(1, 16)); ax.set_yticks(range(15)); ax.set_yticklabels(range(1, 16))
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class' if L == 'a' else '')
    ax.set_title(title, loc='left'); ax.tick_params(length=2)
    panel_letter(ax, L, dx=-0.16, dy=1.04)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label('Share of true class (%)')
fig.savefig('rev1_figs/fig_confusion.png')
check_figure(fig, 'rev1_figs/fig_confusion.png', final_width_in=7.08, min_pt=7, pictures=False)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 7: selective review, known classes and open set
# Shows: Fig. 7: (a) line plot, deferred % across, accuracy of automatic decisions up; XGBoost reaches 0.93 at 12% deferral (wafer) vs 10% (random), TSCMC+PCA 19%. (b) at nominal 10%, 14% reviewed, 42% of unseen-class defects captured; all decisions reach 0.93 at nominal 21% (28% reviewed).
# Changed: panel b thresholds from nested cross-validation; 0.93 point for all automatic decisions marked.
# Methods: fig_selective.png
# 1. Out-of-fold predictions of five-fold cross-validation; panel a uses known-class test defects only.
# 2. Panel a: defects sorted by prediction confidence; the least confident fraction is deferred and accuracy is computed on the rest, then averaged over folds.
# 3. Panel a compares wafer-grouped folds (solid) with random defect-level folds (dashed) and the PCA variant of the cascade.
# 4. Panel b: all test defects including the 54 classes not used for training; the confidence threshold for each test fold is set by nested cross-validation (models trained without that fold score the known-class defects of the other folds).
# 5. Panel b plots the share of all defects sent to review and the share of unseen-class defects captured; the vertical line marks where the accuracy over all automatic decisions first reaches 0.93; one-step XGBoost, wafer-grouped folds.
# Changed: panel b uses nested-calibrated thresholds, extends to 40%, marks the 0.93 point for all decisions, and has headroom so the legend clears the curves.
d = np.array(S['wafer']['XGB']['sel']) * 0 + np.round(np.arange(0, 0.51, 0.01), 2)
fig, axs = plt.subplots(1, 2, figsize=(7.08, 2.9), gridspec_kw=dict(wspace=0.32))
ax = axs[0]
series = [('XGB', 'wafer', '-', 'C0', 'XGBoost'), ('OSSC-RF', 'wafer', '-', 'C1', 'Random forest'), ('TSCMC', 'wafer', '-', 'C2', 'TSCMC'),
          ('TSCMC-PCA', 'wafer', ':', 'C3', 'TSCMC + PCA'), ('XGB', 'random', '--', 'C0', 'XGBoost, random split')]
for cfg, sch, ls, col, lab in series:
    y = np.array(S[sch][cfg]['sel']); ax.plot(100 * d, y, ls=ls, color=col, lw=1.4 if cfg == 'XGB' else 1.0)
ax.axhline(0.93, color='#6B6B6B', lw=0.8, ls=(0, (1, 2)))
ax.text(50, 0.928, 'image-based ADC (0.93)', ha='right', va='top', fontsize=7, color='#6B6B6B')
ends = [(lab, S[sch][cfg]['sel'][30], col) for cfg, sch, ls, col, lab in series]
ax.set_xlim(0, 50); ax.set_ylim(0.80, 1.0)
ax.set_xlabel('Defects deferred to SEM review (%)'); ax.set_ylabel('Accuracy of automatic decisions')
ax.legend([plt.Line2D([], [], color=c, ls=l) for _, _, l, c, _ in series], [s[4] for s in series], loc='lower right', fontsize=7, handlelength=2.2)
panel_letter(ax, 'a', dx=-0.2, dy=1.03)
ax = axs[1]; oc = RES['open_curve']['XGB']; dn = 100 * np.array(oc['d'])
ax.plot(dn, 100 * np.array(oc['review']), color='C0', lw=1.4, label='All defects sent to review')
ax.plot(dn, 100 * np.array(oc['capture']), color='C4', lw=1.4, ls='--', label='Unseen-class defects captured')
ax.plot(dn, dn, color='#6B6B6B', lw=0.8, ls=(0, (1, 2)), label='Nominal deferral')
if oc.get('d093') is not None:      # nominal deferral at which the accuracy over all automatic decisions first reaches 0.93
    x93 = 100 * oc['d093']; ax.axvline(x93, color='black', lw=0.7, ls='-.')
    ax.text(x93 + 0.6, 4, f'accuracy of all automatic\ndecisions reaches 0.93\n({100 * oc["review093"]:.0f}% reviewed)', fontsize=7, ha='left', va='bottom')
ax.set_xlim(0, 40); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))   # headroom keeps the legend off the curves
ax.set_xlabel('Nominal deferral of known-class defects (%)'); ax.set_ylabel('Share (%)')
ax.legend(loc='upper left', fontsize=7)
panel_letter(ax, 'b', dx=-0.2, dy=1.03)
fig.savefig('rev1_figs/fig_selective.png')
check_figure(fig, 'rev1_figs/fig_selective.png', final_width_in=7.08, min_pt=7, pictures=False)
plt.close(fig)

# ---------------------------------------------------------------- Fig. 8: permutation importance (wafer folds)
# Shows: Fig. 8 bar chart: permutation importance across, 15 variables down; var17 most important; the top five carry 55% of the total importance.
# Methods: fig_importance.png
# 1. One-step random forest trained on each wafer-grouped training fold (29 standardized variables, 15 known classes).
# 2. On each test fold, each variable was shuffled five times and the mean drop in accuracy recorded.
# 3. Bars: mean of the five fold-wise values; error bars: SD over folds; the 15 most important variables are shown.
P = RES['perm']; k = 15
fig, ax = plt.subplots(figsize=(3.5, 3.4))
yv = np.arange(k)[::-1]
ax.barh(yv, P['mean'][:k], xerr=P['sd_over_folds'][:k], color='#4C72B0', error_kw=dict(lw=0.8, capsize=1.5), height=0.7)
ax.set_yticks(yv); ax.set_yticklabels(P['order'][:k])
ax.set_xlabel('Decrease in accuracy when shuffled'); ax.margins(x=0.04)
fig.savefig('rev1_figs/fig_importance.png')
check_figure(fig, 'rev1_figs/fig_importance.png', final_width_in=3.5, min_pt=7, pictures=False)
plt.close(fig)

# ---------------------------------------------------------------- Supplementary Fig. S4: VIF of 29 variables
# Shows: Supplementary Fig. S4 bar chart: 29 variables across, VIF up; var8 highest (25.9), five variables above 5 (var8, var13, var16, var24, var25).
# Methods: figS4_vif.png
# 1. All 83,663 defects, 29 classifier input variables (wafer slot number removed).
# 2. VIF of each variable = diagonal of the inverse of the correlation matrix.
# 3. Dashed lines mark the conventional cut-offs 5 and 10.
names = list(RES['vif']); vals = [RES['vif'][n] for n in names]
fig, ax = plt.subplots(figsize=(7.08, 2.4))
ax.bar(range(len(names)), vals, color='white', edgecolor='black', lw=0.7, width=0.7)
for th in (5, 10): ax.axhline(th, color='#6B6B6B', lw=0.8, ls='--')
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90)
ax.set_ylabel('VIF'); ax.set_xlim(-0.6, len(names) - 0.4); ax.set_ylim(0, max(vals) * 1.08)
fig.savefig('rev1_figs/figS4_vif.png')
check_figure(fig, 'rev1_figs/figS4_vif.png', final_width_in=7.08, min_pt=7, pictures=False)
plt.close(fig)

# ---------------------------------------------------------------- Supplementary Fig. S7: reliability diagrams
# Shows: Supplementary Fig. S7 reliability diagrams: mean confidence across, accuracy up, wafer (a) and random (b) splits; ECE of XGBoost 0.026 (wafer) and 0.021 (random), TSCMC hard 0.044 (wafer).
# Methods: figS7_reliability.png
# 1. Out-of-fold predictions of all five folds, known-class test defects, wafer-grouped (a) and random (b) cross-validation.
# 2. Confidence split into 15 equal-width bins; for each bin with at least 30 defects, mean confidence against observed accuracy.
# 3. ECE in the legend: bin-size-weighted mean absolute gap, averaged over folds.
# Changed: legend shortened and moved to the lower right, clear of the curves.
fig, axs = plt.subplots(1, 2, figsize=(7.08, 3.2), gridspec_kw=dict(wspace=0.3))
for ax, sch, L in [(axs[0], 'wafer', 'a'), (axs[1], 'random', 'b')]:
    ax.plot([0, 1], [0, 1], color='#6B6B6B', lw=0.8, ls=(0, (1, 2)))
    for cfg, col, mk, lab in [('XGB', 'C0', 'o', 'XGBoost'), ('OSSC-RF', 'C1', 's', 'Random forest'), ('TSCMC', 'C2', '^', 'TSCMC (hard)'), ('TSCMC-soft', 'C3', 'D', 'TSCMC (soft)')]:
        R = RES['reliability'][sch][cfg]; keep = [i for i in range(15) if R['n'][i] >= 30]
        ax.plot([R['conf'][i] for i in keep], [R['acc'][i] for i in keep], marker=mk, ms=3, lw=1, color=col,
                label=f"{lab}  {S[sch][cfg]['ece'][0]:.3f}")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_xlabel('Mean confidence in bin'); ax.set_ylabel('Observed accuracy in bin')
    ax.set_title('Wafer-grouped' if sch == 'wafer' else 'Random defect-level', loc='left')
    ax.legend(loc='lower right', fontsize=7, title='ECE', title_fontsize=7, handlelength=1.5, borderaxespad=0.2); panel_letter(ax, L, dx=-0.2, dy=1.03)
fig.savefig('rev1_figs/figS7_reliability.png')
check_figure(fig, 'rev1_figs/figS7_reliability.png', final_width_in=7.08, min_pt=7, pictures=False)
plt.close(fig)
