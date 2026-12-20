# Statistical analyses of the 91 coded studies.
# Reads Supplementary_Tables_S1-S5.xlsx (sheet "Table S3 Included studies")
# from the same folder and prints the results reported in the manuscript.
#
# Target types: 1 observed hydraulic state or occurrence, 2 measured
# physicochemical property, 3 computed index or class, 4 model-derived quantity.

import math
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.metrics import cohen_kappa_score

SEED = 2026
N_BOOT = 10000
N_PERM = 20000
N_SIM = 10000
TYPES = [1, 2, 3, 4]

print("Python", sys.version.split()[0], "numpy", np.__version__, "pandas", pd.__version__,
      "scipy", scipy.__version__, "scikit-learn", sklearn.__version__)

df = pd.read_excel("Supplementary_Tables_S1-S5.xlsx", sheet_name="Table S3 Included studies", header=2)
df = df.dropna(subset=["Title"])
A = df["Axis A"].str[1].astype(int).values
B = df["Axis B"].str[1].astype(int).values
C = df["Axis C"].str[1].astype(int).values
T = df["Target type"].astype(int).values
year = df["Year"].astype(int).values
n = len(df)
print("Studies:", n)

# codes of the two coders for the 20 double-coded studies
coder1 = {
    "A": ["A0", "A2", "A2", "A2", "A2", "A1", "A3", "A1", "A3", "A1", "A2", "A3", "A0", "A0", "A2", "A2", "A2", "A1", "A3", "A3"],
    "B": ["B1", "B2", "B2", "B3", "B3", "B1", "B3", "B2", "B3", "B1", "B2", "B3", "B0", "B0", "B2", "B3", "B3", "B1", "B3", "B3"],
    "C": ["C1", "C0", "C0", "C2", "C0", "C1", "C3", "C1", "C2", "C1", "C1", "C2", "C1", "C1", "C0", "C2", "C0", "C1", "C2", "C2"],
}
coder2 = {
    "A": ["A0", "A3", "A2", "A3", "A1", "A1", "A3", "A0", "A3", "A1", "A2", "A3", "A0", "A0", "A2", "A2", "A3", "A1", "A3", "A3"],
    "B": ["B3", "B2", "B3", "B3", "B3", "B1", "B0", "B2", "B3", "B1", "B2", "B3", "B0", "B3", "B2", "B3", "B1", "B1", "B3", "B1"],
    "C": ["C0", "C0", "C0", "C2", "C0", "C1", "C3", "C1", "C0", "C3", "C1", "C2", "C1", "C1", "C0", "C2", "C0", "C1", "C3", "C2"],
}


def wilson(x, m, z=1.96):
    p = x / m
    d = 1 + z**2 / m
    centre = (p + z**2 / (2 * m)) / d
    half = z * math.sqrt(p * (1 - p) / m + z**2 / (4 * m**2)) / d
    return centre - half, centre + half


def newcombe(x1, m1, x2, m2):
    # CI for the difference p2 - p1 (Newcombe hybrid score method)
    p1, p2 = x1 / m1, x2 / m2
    l1, u1 = wilson(x1, m1)
    l2, u2 = wilson(x2, m2)
    diff = p2 - p1
    low = diff - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    high = diff + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return diff, low, high


def crosstab(flag, t):
    tab = np.array([[np.sum(flag & (t == k)), np.sum(~flag & (t == k))] for k in TYPES])
    return tab[tab.sum(axis=1) > 0]


def chi2(flag, t):
    return stats.chi2_contingency(crosstab(flag, t), correction=False)[0]


def cramers_v(flag, t):
    tab = crosstab(flag, t)
    return math.sqrt(stats.chi2_contingency(tab, correction=False)[0] / tab.sum())


def kruskal(v, t):
    return stats.kruskal(*[v[t == k] for k in TYPES if np.any(t == k)])


def epsilon2(v, t):
    return kruskal(v, t).statistic / (len(v) - 1)


def holm(p):
    p = np.asarray(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0
    for rank, i in enumerate(np.argsort(p)):
        prev = max(prev, (m - rank) * p[i])
        adj[i] = min(1, prev)
    return adj


# Inter-coder agreement
print("\nInter-coder agreement (20 studies)")
np.random.seed(SEED)
for axis in "ABC":
    c1 = np.array(coder1[axis])
    c2 = np.array(coder2[axis])
    kappa = cohen_kappa_score(c1, c2)
    boot = []
    for _ in range(N_BOOT):
        idx = np.random.randint(0, len(c1), len(c1))
        k = cohen_kappa_score(c1[idx], c2[idx])
        if not np.isnan(k):
            boot.append(k)
    low, high = np.percentile(boot, [2.5, 97.5])
    print("Axis %s: agreement %.0f%%, kappa %.2f (95%% CI %.2f to %.2f)"
          % (axis, 100 * np.mean(c1 == c2), kappa, low, high))
b_first = np.mean([int(c[1]) >= 2 for c in coder1["B"]])
b_second = np.mean([int(c[1]) >= 2 for c in coder2["B"]])
print("B2 or B3: first coder %.0f%%, second coder %.0f%%" % (100 * b_first, 100 * b_second))

# Main proportions with Wilson 95% CI
print("\nProportions (n = %d)" % n)
for name, flag in [("A2 or A3", A >= 2), ("A3", A == 3), ("B2 or B3", B >= 2),
                   ("B0", B == 0), ("C0", C == 0), ("C3", C == 3)]:
    x = flag.sum()
    low, high = wilson(x, n)
    print("%-9s %2d of %d, %.0f%% (95%% CI %.0f%% to %.0f%%)" % (name, x, n, 100 * x / n, 100 * low, 100 * high))
for k in TYPES:
    x = np.sum((A == 3) & (T == k))
    m = np.sum(T == k)
    print("A3, target type %d: %d of %d, %.0f%%" % (k, x, m, 100 * x / m))

# Correlations between axes
print("\nSpearman correlations")
for name, u, v in [("A-B", A, B), ("A-C", A, C), ("B-C", B, C)]:
    rho, p = stats.spearmanr(u, v)
    print("%s: rho %.2f, p = %.2g" % (name, rho, p))

# Comparisons across target types
print("\nComparisons across target types")
rng = np.random.default_rng(SEED)


def chi2_perm(flag, t):
    obs = chi2(flag, t)
    count = 0
    for _ in range(N_PERM):
        if chi2(flag, rng.permutation(t)) >= obs:
            count += 1
    return obs, (count + 1) / (N_PERM + 1)


chi_a3, p_a3 = chi2_perm(A == 3, T)
chi_c0, p_c0 = chi2_perm(C == 0, T)
kw_a = kruskal(A, T)
kw_b = kruskal(B, T)
print("A3: chi2 = %.1f, permutation p = %.4f, V = %.2f" % (chi_a3, p_a3, cramers_v(A == 3, T)))
print("Axis A: H = %.1f, p = %.4f, epsilon2 = %.2f" % (kw_a.statistic, kw_a.pvalue, epsilon2(A, T)))
print("Axis B: H = %.1f, p = %.4f, epsilon2 = %.2f" % (kw_b.statistic, kw_b.pvalue, epsilon2(B, T)))
print("C0: chi2 = %.1f, permutation p = %.4f, V = %.2f" % (chi_c0, p_c0, cramers_v(C == 0, T)))
for k in TYPES:
    print("C0, target type %d: %.0f%%" % (k, 100 * np.mean(C[T == k] == 0)))
keep = T != 4
chi_x, p_x = chi2_perm((A == 3)[keep], T[keep])
print("A3 without model-derived targets: chi2 = %.1f, permutation p = %.4f" % (chi_x, p_x))

# A3 up to 2024 versus 2025-2026
print("\nA3 over time")
early = year <= 2024
x1, m1 = np.sum((A == 3) & early), np.sum(early)
x2, m2 = np.sum((A == 3) & ~early), np.sum(~early)
p_fisher = stats.fisher_exact([[x1, m1 - x1], [x2, m2 - x2]])[1]
diff, low, high = newcombe(x1, m1, x2, m2)
print("Up to 2024: %d of %d (%.0f%%), 2025-2026: %d of %d (%.0f%%)"
      % (x1, m1, 100 * x1 / m1, x2, m2, 100 * x2 / m2))
print("Difference %.1f points (95%% CI %.0f to %.0f), Fisher p = %.2f"
      % (100 * diff, 100 * low, 100 * high, p_fisher))

# Holm correction across the five tests
print("\nHolm correction")
tests = ["Axis A", "A3", "Axis B", "C0", "A3 over time"]
raw = [kw_a.pvalue, p_a3, kw_b.pvalue, p_c0, p_fisher]
for name, p, q in zip(tests, raw, holm(raw)):
    print("%-13s p = %.4f, adjusted p = %.3f" % (name, p, q))

# Bootstrap 95% CI for effect sizes
print("\nBootstrap CI for effect sizes")
rng = np.random.default_rng(SEED)
boot = {"V A3": [], "V C0": [], "epsilon2 A": [], "epsilon2 B": []}
for _ in range(N_BOOT):
    idx = rng.integers(0, n, n)
    a, b, c, t = A[idx], B[idx], C[idx], T[idx]
    if len(set(t)) < 4:
        continue
    boot["V A3"].append(cramers_v(a == 3, t))
    boot["V C0"].append(cramers_v(c == 0, t))
    boot["epsilon2 A"].append(epsilon2(a, t))
    boot["epsilon2 B"].append(epsilon2(b, t))
observed = {"V A3": cramers_v(A == 3, T), "V C0": cramers_v(C == 0, T),
            "epsilon2 A": epsilon2(A, T), "epsilon2 B": epsilon2(B, T)}
for name, values in boot.items():
    low, high = np.percentile(values, [2.5, 97.5])
    print("%-10s %.2f (95%% CI %.2f to %.2f)" % (name, observed[name], low, high))

# Sensitivity to coding disagreement
# Each level given by the first coder is redrawn from the codes the second
# coder gave to studies at that level among the 20 double-coded studies.
print("\nMonte Carlo sensitivity analysis")
rng = np.random.default_rng(SEED)
transitions = {}
for axis in "ABC":
    x = np.array([int(c[1]) for c in coder1[axis]])
    y = np.array([int(c[1]) for c in coder2[axis]])
    transitions[axis] = {k: y[x == k] for k in range(4) if np.any(x == k)}
levels = {"A": A, "B": B, "C": C}


def redraw(axis):
    tr = transitions[axis]
    return np.array([rng.choice(tr[k]) if k in tr else k for k in levels[axis]])


runs = []
for _ in range(N_SIM):
    a, b, c = redraw("A"), redraw("B"), redraw("C")
    p_chi = stats.chi2_contingency(crosstab(a == 3, T), correction=False)[1]
    p_kw = kruskal(a, T).pvalue
    runs.append([np.mean(a == 3), np.mean(c == 0), np.mean(b >= 2), p_chi, p_kw])
runs = np.array(runs)
for j, name in enumerate(["A3", "C0", "B2 or B3"]):
    low, high = np.percentile(runs[:, j], [2.5, 97.5])
    print("%-9s %.0f%% to %.0f%% (max %.0f%%)" % (name, 100 * low, 100 * high, 100 * runs[:, j].max()))
print("A3 by target type, p < 0.05 in %.0f%% of runs" % (100 * np.mean(runs[:, 3] < 0.05)))
print("Axis A by target type, p < 0.05 in %.0f%% of runs" % (100 * np.mean(runs[:, 4] < 0.05)))
