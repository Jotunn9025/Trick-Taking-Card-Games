# Reviewer Comment #4 — Changes Made in `paper/source/main.tex` (`firstinstruction` branch)

> **Reviewer Comment #4:**
> *"The use of Nash equilibrium in the title and throughout the manuscript requires stronger justification. Improved bid accuracy does not necessarily establish convergence towards a Nash equilibrium. The authors should either provide supporting evidence or moderate their claims."*

---

## 1. Title Preserved
- Kept `\title{PANES : Policy-guided Asymmetric Nash Equilibrium Search}` (line 48) and the `PANES` expansion (line 127) unchanged.

## 2. Diluted Nash Equilibrium Claims
- **Introduction (line 125):** Changed `"NFSP learns equilibrium strategies"` to `"NFSP learns equilibrium-motivated self-play strategies"`.
- **Related Work (line 140):** Clarified that NFSP approximates Nash equilibria in **two-player zero-sum games**, and noted that formal equilibrium guarantees do not carry over directly to four-player general-sum games with reward shaping.
- **Related Work (line 144):** Changed `"equilibrium policies are learned offline"` to `"average policies are learned offline"`.
- **Problem Formulation (line 157):** Changed `"find a joint policy profile ... approaching a Nash equilibrium"` to `"learn a stabilized joint policy profile ... motivated by Nash equilibrium approximation"`.
- **Training Convergence (line 399):** Replaced `"converging to $12.1\%$ accuracy---a $57\%$ improvement over random, consistent with approximate Nash equilibrium"` with `"stabilizing around $12.1\%$ mean bid accuracy over the final 60K episodes (reaching $12.6\%$ at episode 600{,}000 in Table~\ref{tab:milestones})---a $57\%$ improvement over random, reflecting empirical policy stabilization in self-play rather than verified convergence to a Nash equilibrium."`
- **Limitations (lines 537–539):**
  - Updated `"aggregate equilibrium average policies"` to `"static average policies"`.
  - Added an **Absence of Exploitability Guarantees** paragraph explaining that computing exact exploitability (e.g., `NashConv`) is intractable in four-player Judgement with dense reward shaping, so the reported metrics reflect empirical training stability and relative performance gains rather than verified convergence to a Nash equilibrium.
- **Conclusion (line 561):** Changed `"combining offline equilibrium learning"` to `"combining offline equilibrium-motivated self-play"`.

## 3. Spelling & Consistency Fixes
- **Line 125:** `"seperating"` → `"separating"`, `"eeward"` → `"reward"`, `"doesnt"` → `"doesn't"`.
- **Line 140:** `"an combination"` → `"a combination"`, ``"learned equilibria`"`` → `"learned policies"`.
- **Line 360:** `"achievs"` → `"achieves"`.
- **Lines 364 & 384 (McNemar statistic):** Clarified `continuity-corrected $\chi^2 = 79.66$` in text and caption (matching `src/ttcg/analysis/statistics.py`), noting `uncorrected $\chi^2 = 80.53$ in the plot`.
- **Line 399 (Training accuracy):** Reconciled `12.1%` (final 60K-episode mean) with `12.6%` (single checkpoint at episode `600,000` in Table IV).
