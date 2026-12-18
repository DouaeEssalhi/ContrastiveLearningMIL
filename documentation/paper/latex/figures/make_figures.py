"""Draws Figures 3-8 of the paper as PDF files with the paper's own fonts (Latin Modern, via pdflatex).

Run from this folder:  python make_figures.py
Needs matplotlib and a TeX installation with pdflatex and lmodern. All numbers are typed in below,
copied from the result files of the cross-validation (v10), positive-control (v13), noisy-control (v14) and
hidden-pattern control (v15) runs."""
import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False, 'font.family': 'serif', 'font.size': 8,
    'pgf.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{textcomp}',
    'axes.linewidth': 0.6, 'axes.edgecolor': '#555555', 'axes.labelsize': 8.5, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'legend.fontsize': 7.5, 'legend.frameon': False, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})
BLUE, ORANGE, INK, MID, LIGHT, GRID = '#2F6B9A', '#C46A1A', '#2B2F36', '#7D8796', '#B9BFC8', '#E6E3DD'
W = 6.2  # inches, the text width


def minus(v, digits=3, plus=True):
    s = f'{abs(v):.{digits}f}'
    if v < 0 and float(s) != 0: return r'\textminus' + s
    return ('+' if plus and v > 0 and float(s) != 0 else '') + s


def clean(ax, grid_y=True):
    for side in ('top', 'right'): ax.spines[side].set_visible(False)
    if grid_y: ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


# ---------------------------------------------------------------- Figure 3: prevalence by billing decile
providers = [460, 460, 460, 459, 460, 460, 459, 460, 460, 460]
fraud = [2, 0, 0, 3, 2, 5, 15, 37, 88, 278]
prev = [100 * f / p for f, p in zip(fraud, providers)]
overall = 100 * sum(fraud) / sum(providers)
fig, ax = plt.subplots(figsize=(W, 2.35))
x = range(1, 11)
ax.bar(x, prev, width=0.62, color=[BLUE if d == 10 else LIGHT for d in x], edgecolor='none', zorder=2)
for d, v in zip(x, prev):
    ax.text(d, v + 1.2, f'{v:.1f}\\%', ha='center', va='bottom', fontsize=7.5, color=INK)
ax.axhline(overall, color=MID, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
ax.text(0.55, overall + 1.6, f'all providers: {overall:.1f}\\%', fontsize=7.5, color=MID, ha='left')
ax.set_xticks(list(x)); ax.set_xlim(0.4, 10.6); ax.set_ylim(0, 68)
ax.set_yticks([0, 20, 40, 60]); ax.set_yticklabels(['0\\%', '20\\%', '40\\%', '60\\%'])
ax.set_xlabel('Decile of total reimbursement (1 = lowest, 10 = highest)')
ax.set_ylabel('Providers flagged')
clean(ax)
fig.savefig('fig3_prevalence_by_decile.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Figure 4: AP by label budget
budgets = ['10\\%', '25\\%', '50\\%', '100\\%']
series = [  # name, values, colour, width, dashes
    ('XGBoost', [0.6082, 0.6522, 0.6885, 0.7244], BLUE, 1.9, None),
    ('Logistic, 4 scalars', [0.6840, 0.6877, 0.6961, 0.6953], INK, 1.0, (0, (1.2, 1.6))),
    ('Aggregate MLP', [0.5969, 0.6857, 0.6946, 0.7053], MID, 1.0, None),
    ('MIL, max pooling', [0.6353, 0.6868, 0.6912, 0.6982], MID, 1.0, None),
    ('MIL, sum pooling', [0.6801, 0.6867, 0.6892, 0.6934], LIGHT, 1.0, None),
    ('MIL, attention pooling', [0.5863, 0.6799, 0.6939, 0.6929], LIGHT, 1.0, None),
]
ranker = 0.6863
fig, ax = plt.subplots(figsize=(W, 2.9))
xs = range(4)
ax.axhline(ranker, color=ORANGE, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1)
for name, vals, col, lw, dash in series[::-1]:
    ax.plot(xs, vals, color=col, linewidth=lw, linestyle=dash if dash else '-', zorder=3 if name == 'XGBoost' else 2)
    ax.scatter(xs, vals, s=10 if name != 'XGBoost' else 16, color=col, zorder=4 if name == 'XGBoost' else 3, linewidths=0)
ends = sorted([(v[-1], n, c) for n, v, c, _, _ in series] + [(ranker, 'Billing ranker (no labels)', ORANGE)], reverse=True)
placed, last = [], None
for v, n, c in ends:  # spread the end labels so that they do not overlap
    yl = v if last is None else min(v, last - 0.0098)
    placed.append((v, yl, n, c)); last = yl
for v, yl, n, c in placed:
    ax.annotate(f'{n} {v:.3f}', xy=(3, v), xytext=(3.12, yl), fontsize=7.5, va='center', color=c if c in (BLUE, ORANGE) else INK,
                fontweight='bold' if n == 'XGBoost' else 'normal',
                arrowprops=dict(arrowstyle='-', color=LIGHT, linewidth=0.6, shrinkA=1, shrinkB=2, relpos=(0, 0.5)))
ax.set_xticks(list(xs)); ax.set_xticklabels(budgets); ax.set_xlim(-0.15, 3.05)
ax.set_ylim(0.575, 0.735); ax.set_yticks([0.58, 0.62, 0.66, 0.70]); ax.set_ylabel('Average precision (mean of 3 folds)')
ax.set_xlabel('Label budget (fitting and selection labels)')
clean(ax)
fig.subplots_adjust(right=0.72)
fig.savefig('fig4_ap_by_budget.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Figure 5: pretraining effects, cross-validation
methods = [('claim', 'Claim-level', '#0072B2'), ('bag', 'Bag-level', '#56B4E9'), ('bagsum', 'Size-preserving bag', '#009E73'),
           ('tne', 'Tailored, 9 inputs', '#E69F00'), ('tfull', 'Tailored, 16 inputs', '#D55E00'),
           ('tnm', 'Tailored, 16 inputs, random batches', '#CC79A7')]
E = {  # (start, method) -> [(delta, low, high) at 10, 25, 50, 100% of labels]
    ('cold', 'claim'): [(0.0029, -0.0035, 0.0086), (-0.0043, -0.0090, 0.0004), (-0.0033, -0.0069, 0.0005), (-0.0037, -0.0081, 0.0003)],
    ('cold', 'bag'): [(-0.0037, -0.0085, 0.0013), (-0.0034, -0.0082, 0.0019), (0.0001, -0.0039, 0.0043), (-0.0034, -0.0077, 0.0001)],
    ('cold', 'bagsum'): [(0.0075, 0.0017, 0.0126), (-0.0002, -0.0056, 0.0056), (0.0004, -0.0024, 0.0035), (-0.0023, -0.0065, 0.0015)],
    ('cold', 'tne'): [(0.0010, -0.0056, 0.0071), (-0.0004, -0.0048, 0.0044), (-0.0014, -0.0047, 0.0023), (-0.0042, -0.0081, -0.0005)],
    ('cold', 'tfull'): [(-0.0168, -0.0259, -0.0072), (-0.0119, -0.0185, -0.0050), (-0.0049, -0.0095, 0.0001), (-0.0053, -0.0089, -0.0017)],
    ('cold', 'tnm'): [(-0.0092, -0.0175, -0.0010), (-0.0068, -0.0127, -0.0007), (-0.0021, -0.0064, 0.0023), (-0.0030, -0.0066, 0.0006)],
    ('warm', 'claim'): [(-0.0081, -0.0125, -0.0036), (-0.0015, -0.0034, 0.0003), (-0.0008, -0.0023, 0.0009), (-0.0003, -0.0016, 0.0010)],
    ('warm', 'bag'): [(0.0048, 0.0016, 0.0082), (-0.0003, -0.0020, 0.0016), (0.0001, -0.0008, 0.0012), (-0.0003, -0.0015, 0.0009)],
    ('warm', 'bagsum'): [(0.0036, 0.0005, 0.0067), (-0.0013, -0.0027, 0.0003), (0.0009, -0.0003, 0.0020), (-0.0002, -0.0015, 0.0010)],
    ('warm', 'tne'): [(-0.0075, -0.0111, -0.0037), (0.0003, -0.0008, 0.0013), (0.0005, -0.0003, 0.0013), (-0.0006, -0.0021, 0.0010)],
    ('warm', 'tfull'): [(-0.0040, -0.0101, 0.0022), (0.0045, 0.0011, 0.0078), (0.0031, 0.0014, 0.0047), (-0.0009, -0.0020, 0.0002)],
    ('warm', 'tnm'): [(-0.0087, -0.0146, -0.0025), (0.0033, -0.0001, 0.0067), (0.0039, 0.0020, 0.0058), (0.0002, -0.0007, 0.0011)],
}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.75), sharey=True)
for ax, start, title in zip(axes, ('cold', 'warm'), ('Cold start', 'Warm start')):
    ax.axhspan(-0.02, 0.02, color='#EFEDE8', zorder=0, linewidth=0)
    ax.axhline(0, color='#555555', linewidth=0.7, zorder=1)
    for k, (slug, name, col) in enumerate(methods):
        for b, (d, lo, hi) in enumerate(E[(start, slug)]):
            xpos = b + (k - 2.5) * 0.12
            ax.plot([xpos, xpos], [lo, hi], color=col, linewidth=1.2, zorder=2)
            ax.scatter([xpos], [d], s=9, color=col, zorder=3, linewidths=0)
    ax.set_title(title, fontsize=8.5, loc='left', pad=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(budgets); ax.set_xlim(-0.55, 3.55)
    ax.set_xlabel('Label budget')
    clean(ax, grid_y=False)
axes[0].annotate(r'Tailored, 16 inputs: \textminus0.017', xy=(0 + 1.5 * 0.12, -0.0259), xytext=(0.45, -0.0272),
                 fontsize=7, color=INK, va='center', arrowprops=dict(arrowstyle='-', color=MID, linewidth=0.5, shrinkA=0, shrinkB=1))
axes[0].set_ylim(-0.03, 0.025)
axes[0].set_yticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02])
axes[0].set_yticklabels([minus(t, 2) for t in [-0.03, -0.02, -0.01, 0, 0.01, 0.02]])
axes[0].set_ylabel('AP, pretrained minus not pretrained')
axes[1].text(3.5, 0.0215, r'shaded: $\pm$0.02 AP', fontsize=7, color=MID, ha='right', va='bottom')
handles = [Line2D([0], [0], color=c, marker='o', markersize=3.5, linewidth=1.2) for _, _, c in methods]
fig.legend(handles, [n for _, n, _ in methods], loc='upper center', ncol=3, bbox_to_anchor=(0.53, 1.12), handlelength=1.6,
           columnspacing=1.4)
fig.subplots_adjust(wspace=0.06)
fig.savefig('fig5_pretraining_effects.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Figure 6: positive control
rates = ['0\\% (original)', '1\\%', '5\\%', '20\\%']
P = {  # (labels, model) -> [(delta, low, high) at rates 0, 1, 5, 20%]; differences from the logistic model on 4 scalars
    ('10', 'milcold'): [(-0.0644, -0.0803, -0.0453), (-0.0243, -0.0426, -0.0050), (0.1446, 0.1154, 0.1751), (0.2341, 0.2009, 0.2682)],
    ('10', 'milwarm'): [(-0.0102, -0.0168, -0.0039), (-0.0035, -0.0136, 0.0064), (0.1636, 0.1383, 0.1900), (0.2485, 0.2155, 0.2823)],
    ('10', 'xgb'): [(-0.0758, -0.1103, -0.0367), (-0.0533, -0.0857, -0.0138), (0.0299, -0.0029, 0.0636), (0.2352, 0.1978, 0.2690)],
    ('10', 'logsum'): [(-0.0050, -0.0247, 0.0173), (0.0010, -0.0194, 0.0237), (0.0777, 0.0519, 0.1049), (0.2305, 0.1926, 0.2689)],
    ('100', 'milcold'): [(-0.0051, -0.0166, 0.0087), (0.0863, 0.0648, 0.1066), (0.2285, 0.1955, 0.2621), (0.2801, 0.2435, 0.3136)],
    ('100', 'milwarm'): [(-0.0006, -0.0025, 0.0013), (0.0559, 0.0439, 0.0673), (0.2232, 0.1903, 0.2568), (0.2780, 0.2410, 0.3116)],
    ('100', 'xgb'): [(0.0291, 0.0043, 0.0549), (0.0481, 0.0236, 0.0741), (0.1408, 0.1114, 0.1704), (0.2701, 0.2332, 0.3041)],
    ('100', 'logsum'): [(-0.0049, -0.0181, 0.0090), (0.0011, -0.0140, 0.0166), (0.1045, 0.0798, 0.1310), (0.2300, 0.1882, 0.2725)],
}
models = [('milcold', 'MIL, cold start', BLUE, 'o', True), ('milwarm', 'MIL, warm start', BLUE, 'o', False),
          ('xgb', 'XGBoost, 14 summaries', MID, 's', True), ('logsum', 'Logistic, 14 summaries', MID, 's', False)]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
for ax, lab, title in zip(axes, ('10', '100'), ('10\\% of labels', '100\\% of labels')):
    ax.axhline(0, color='#555555', linewidth=0.7, zorder=1)
    for k, (slug, name, col, mk, filled) in enumerate(models):
        for r, (d, lo, hi) in enumerate(P[(lab, slug)]):
            xpos = r + (k - 1.5) * 0.16
            ax.plot([xpos, xpos], [lo, hi], color=col, linewidth=1.2, alpha=1 if filled else 0.65, zorder=2)
            ax.scatter([xpos], [d], s=16, marker=mk, facecolor=col if filled else 'white', edgecolor=col, linewidths=0.9, zorder=3)
    ax.set_title(title, fontsize=8.5, loc='left', pad=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(rates); ax.set_xlim(-0.5, 3.5)
    ax.set_xlabel('Planting rate')
    clean(ax)
a = axes[1]
d, lo, hi = P[('100', 'milcold')][1]
a.text(1 - 1.5 * 0.16, hi + 0.012, minus(d), ha='center', va='bottom', fontsize=7, color=BLUE)
d, lo, hi = P[('100', 'logsum')][1]
a.text(1 + 1.5 * 0.16, lo - 0.014, minus(d), ha='center', va='top', fontsize=7, color=MID)
axes[0].set_ylim(-0.125, 0.33); axes[0].set_yticks([-0.1, 0, 0.1, 0.2, 0.3])
axes[0].set_yticklabels([minus(t, 1) for t in [-0.1, 0, 0.1, 0.2, 0.3]])
axes[0].set_ylabel('AP minus logistic model on 4 scalars')
handles = [Line2D([0], [0], color=c, marker=m, markersize=4, markerfacecolor=c if f else 'white', linewidth=1.2)
           for _, _, c, m, f in models]
fig.legend(handles, [n for _, n, _, _, _ in models], loc='upper center', ncol=4, bbox_to_anchor=(0.53, 1.06),
           handlelength=1.8, columnspacing=1.4)
fig.subplots_adjust(wspace=0.06)
fig.savefig('fig6_positive_control.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Figure 7: noisy positive control (v14)
levels = ['none', '1 in 10', '1 in 3', 'all']
Q = {  # (labels, model) -> [(delta, low, high) at q = 0, 0.1, 1/3, 1]; differences from the logistic model on 4 scalars
    ('10', 'milcold'): [(0.1446, 0.1154, 0.1751), (0.0827, 0.0553, 0.1104), (-0.0113, -0.0315, 0.0113), (-0.0672, -0.0838, -0.0474)],
    ('10', 'milwarm'): [(0.1636, 0.1383, 0.1900), (0.1158, 0.0930, 0.1381), (0.0271, 0.0124, 0.0409), (-0.0157, -0.0239, -0.0077)],
    ('10', 'xgb'): [(0.0299, -0.0029, 0.0636), (0.0039, -0.0293, 0.0410), (-0.0207, -0.0549, 0.0182), (-0.0724, -0.1040, -0.0326)],
    ('10', 'logsum'): [(0.0777, 0.0519, 0.1049), (0.0650, 0.0398, 0.0916), (0.0376, 0.0153, 0.0614), (-0.0003, -0.0196, 0.0218)],
    ('100', 'milcold'): [(0.2293, 0.1961, 0.2628), (0.1611, 0.1321, 0.1889), (0.0938, 0.0710, 0.1163), (-0.0087, -0.0200, 0.0051)],
    ('100', 'milwarm'): [(0.2268, 0.1931, 0.2614), (0.1752, 0.1463, 0.2042), (0.1069, 0.0836, 0.1297), (-0.0015, -0.0028, -0.0004)],
    ('100', 'xgb'): [(0.1408, 0.1114, 0.1704), (0.1106, 0.0835, 0.1413), (0.0741, 0.0489, 0.1028), (0.0381, 0.0154, 0.0613)],
    ('100', 'logsum'): [(0.1045, 0.0798, 0.1310), (0.0824, 0.0584, 0.1067), (0.0525, 0.0342, 0.0706), (0.0033, -0.0103, 0.0179)],
}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
for ax, lab, title in zip(axes, ('10', '100'), ('10\\% of labels', '100\\% of labels')):
    ax.axhline(0, color='#555555', linewidth=0.7, zorder=1)
    for k, (slug, name, col, mk, filled) in enumerate(models):
        for r, (d, lo, hi) in enumerate(Q[(lab, slug)]):
            xpos = r + (k - 1.5) * 0.16
            ax.plot([xpos, xpos], [lo, hi], color=col, linewidth=1.2, alpha=1 if filled else 0.65, zorder=2)
            ax.scatter([xpos], [d], s=16, marker=mk, facecolor=col if filled else 'white', edgecolor=col, linewidths=0.9, zorder=3)
    ax.set_title(title, fontsize=8.5, loc='left', pad=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(levels); ax.set_xlim(-0.6, 3.5)
    clean(ax)
for r, (d, lo, hi) in enumerate(Q[('100', 'milcold')]):
    if r < 3: axes[1].text(r - 1.5 * 0.16, hi + 0.008, minus(d), ha='center', va='bottom', fontsize=6.5, color=BLUE)
    else: axes[1].text(r - 1.5 * 0.16, lo - 0.008, minus(d), ha='center', va='top', fontsize=6.5, color=BLUE)
axes[0].set_ylim(-0.125, 0.31); axes[0].set_yticks([-0.1, 0, 0.1, 0.2, 0.3])
axes[0].set_yticklabels([minus(t, 1) for t in [-0.1, 0, 0.1, 0.2, 0.3]])
fig.supxlabel('Unflagged providers that also carry the pattern', fontsize=8.5, y=-0.04)
axes[0].set_ylabel('AP minus logistic model on 4 scalars')
fig.legend(handles, [n for _, n, _, _, _ in models], loc='upper center', ncol=4, bbox_to_anchor=(0.53, 1.06),
           handlelength=1.8, columnspacing=1.4)
fig.subplots_adjust(wspace=0.06)
fig.savefig('fig7_noisy_control.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Figure 8: hidden-pattern control (v15)
strengths = ['none', '1/4', '1/2', 'all']
H = {  # (labels, model) -> [(delta, low, high) at s = 0, 1/4, 1/2, 1]; differences from the logistic model on 4 scalars
    ('10', 'milcold'): [(-0.0652, -0.0813, -0.0461), (-0.0585, -0.0750, -0.0395), (-0.0242, -0.0416, -0.0059), (0.1198, 0.0926, 0.1453)],
    ('10', 'milwarm'): [(-0.0102, -0.0168, -0.0039), (-0.0189, -0.0272, -0.0112), (-0.0150, -0.0233, -0.0066), (0.0816, 0.0621, 0.0999)],
    ('100', 'milcold'): [(-0.0027, -0.0149, 0.0113), (0.0260, 0.0131, 0.0414), (0.1035, 0.0827, 0.1242), (0.2406, 0.2064, 0.2723)],
    ('100', 'milwarm'): [(-0.0006, -0.0025, 0.0013), (-0.0008, -0.0021, 0.0004), (0.0526, 0.0428, 0.0618), (0.2202, 0.1891, 0.2500)],
}
REF = {'10': [-0.0393, 0.0597, 0.1619, 0.2613], '100': [-0.0053, 0.0765, 0.1664, 0.2622]}  # rule-aware reference, no interval
hmodels = [('milcold', 'MIL, cold start', BLUE, 'o', True), ('milwarm', 'MIL, warm start', BLUE, 'o', False)]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
for ax, lab, title in zip(axes, ('10', '100'), ('10\\% of labels', '100\\% of labels')):
    ax.axhline(0, color='#555555', linewidth=0.7, zorder=1)
    ax.plot(range(4), REF[lab], color=ORANGE, linewidth=1.0, linestyle=(0, (3, 2)), marker='D', markersize=3.2, zorder=2)
    for k, (slug, name, col, mk, filled) in enumerate(hmodels):
        for r, (d, lo, hi) in enumerate(H[(lab, slug)]):
            xpos = r + (k - 0.5) * 0.18
            ax.plot([xpos, xpos], [lo, hi], color=col, linewidth=1.2, alpha=1 if filled else 0.65, zorder=3)
            ax.scatter([xpos], [d], s=16, marker=mk, facecolor=col if filled else 'white', edgecolor=col, linewidths=0.9, zorder=4)
    ax.set_title(title, fontsize=8.5, loc='left', pad=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(strengths); ax.set_xlim(-0.5, 3.5)
    clean(ax)
for r, (d, lo, hi) in enumerate(H[('10', 'milcold')]):
    if r > 0: axes[0].annotate('', xy=(r - 0.30, REF['10'][r]), xytext=(r - 0.30, d),
                               arrowprops=dict(arrowstyle='<->', color=MID, linewidth=0.6, shrinkA=0, shrinkB=0))
axes[0].set_ylim(-0.11, 0.30); axes[0].set_yticks([-0.1, 0, 0.1, 0.2, 0.3])
axes[0].set_yticklabels([minus(t, 1) for t in [-0.1, 0, 0.1, 0.2, 0.3]])
fig.supxlabel('Strength: share of donor--recipient pairs in flagged providers that swap amounts', fontsize=8.5, y=-0.04)
axes[0].set_ylabel('AP minus logistic model on 4 scalars')
handles = [Line2D([0], [0], color=c, marker=m, markersize=4, markerfacecolor=c if f else 'white', linewidth=1.2) for _, _, c, m, f in hmodels]
handles.append(Line2D([0], [0], color=ORANGE, marker='D', markersize=3.2, linewidth=1.0, linestyle=(0, (3, 2))))
fig.legend(handles, [n for _, n, _, _, _ in hmodels] + ['Reference told where to look'], loc='upper center', ncol=3,
           bbox_to_anchor=(0.53, 1.06), handlelength=2.2, columnspacing=1.4)
fig.subplots_adjust(wspace=0.06)
fig.savefig('fig8_hidden_control.pdf'); plt.close(fig)
print('figures written')
