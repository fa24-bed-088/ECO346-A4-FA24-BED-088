# ECO346 Assignment 4 (Fall 2026, Section B): foreign remittances across Pakistan's districts

**Registration number:** FA24-BED-088, so N = 88 and k = ((88 − 1) mod 126) + 1 = **88**.
**Focus district:** the 88th row of `pslm2019_district_codes.csv` = **Sanghar** (dist_code 319, Sindh).
**Language:** Python (pandas, geopandas, mapclassify, matplotlib). All data are read directly from the course repository URLs inside `code/analysis.py`; there are no local copies. Run `python code/analysis.py` to reproduce everything.

A household receives foreign remittances if `hh_inc_remit_for > 0`. The 19 households with a missing value are excluded from every share. Shares are weighted by `hhweight`.
Projection on all maps: **Albers equal-area conic** (standard parallels 25°N and 35°N, central meridian 69.5°E).

Files: `code/analysis.py` · `figures/fig1_own_vs_fisher_jenks.svg` · `figures/fig2_province_vs_district.svg` · `figures/fig3_redesign_dotplot_ci.svg` · `results/district_shares.csv` · `results/province_shares.csv`

---

## Q1. District shares and the join

Shares are computed for all 126 PSLM districts (full table in `results/district_shares.csv`). The household counts match the `n_households` column of the district-code file exactly.

| Item | Value |
|---|---|
| Map units in the gpkg | 133 |
| **Map units that receive a value** | **126** (7 receive none: Gilgit-Baltistan, Azad Jammu and Kashmir, Panjgur, Jhal Magsi, Chagai, Zhob, Musakhel) |
| **Districts with fewer than 50 households** | **7** (Awaran 46, Duki 37, Gwadar 49, Kohlu 44, Lasbela 43, Shaheed Sikandar Abad 37, Sherani 26) |
| **Districts with a share of exactly zero** | **43** |

## Q2. When quantiles break down

**2.1 Five-class quantile breaks.** Break values (minimum, then the 20th, 40th, 60th, 80th percentile and the maximum): **0, 0, 0.77, 3.62, 9.57, 37.68** (% of households).

What goes wrong: the first two breaks are both 0, so the first class has zero width. 43 of the 126 districts (34 %) are tied at exactly 0, which is more than the 25 districts (20 %) a quintile class should hold. A quantile rule cannot split tied values. Software therefore either drops or empties a class or, as in mapclassify, gives class sizes of 43 / 8 / 25 / 25 / 25. The "lowest class" is just the zeros, the second class is nearly empty, and the equal-count idea behind quantiles no longer holds.

**2.2 Two maps** (`figures/fig1_own_vs_fisher_jenks.svg`).

![Figure 1: own classification vs Fisher-Jenks](figures/fig1_own_vs_fisher_jenks.svg)
 Both use the same five-colour sequential palette. Gray = not surveyed, labelled; districts with fewer than 50 households are hatched in red; the yellow star marks Sanghar.

| Class | A. Own classification (% of households) | Districts | B. Fisher–Jenks (% of households) | Districts |
|---|---|---|---|---|
| 1 | exactly 0 | 43 | 0 – 2.75 | 71 |
| 2 | > 0 – 1.98 | 21 | 2.75 – 8.39 | 28 |
| 3 | 1.98 – 5.26 | 21 | 8.39 – 15.84 | 16 |
| 4 | 5.26 – 11.80 | 20 | 15.84 – 25.89 | 6 |
| 5 | 11.80 – 37.68 | 21 | 25.89 – 37.68 | 5 |

Own design: zero is its own class, and the 83 non-zero districts are split at their quartiles (1.98, 5.26, 11.80). Fisher–Jenks was computed with `mapclassify.FisherJenks(k=5)` on the 126 district shares (upper bounds shown).

**2.3 Defence of my classification (≤ 80 words).**
Zero means something different from a small positive share, and 43 districts sit exactly there. Fisher–Jenks lumps those with everything up to 2.75 % and puts 71 of 126 districts, over half the country, into one colour, so the lower half of the map shows no variation. My zero class keeps the zeros visible, and quartiles of the rest give about 21 districts per class, so each colour is used and the breaks are readable.

## Q3. Province against district

**3.1 Weighted provincial shares** (Islamabad grouped with Punjab through `pslm_prov`; computed from the household file):

| Province | Share of households receiving foreign remittances |
|---|---|
| Khyber Pakhtunkhwa | **12.7 %** |
| Punjab (incl. Islamabad) | **5.6 %** |
| Sindh | **0.3 %** |
| Balochistan | **0.4 %** |

**3.2**

![Figure 2: province vs district on one common scale](figures/fig2_province_vs_district.svg)

`figures/fig2_province_vs_district.svg`: province map (A) beside the district map (B), with the same five class breaks (my classification from Q2) and the same palette. The five unsurveyed Balochistan districts are gray in both, so the Balochistan value covers only its 28 surveyed districts.

**3.3 What the province map hides (≤ 80 words).**
A province colour implies every district looks alike, but the range inside provinces is large. Punjab is 5.6 %, yet Gujrat is 29.1 %, five times the average, while Lahore is far lower. Khyber Pakhtunkhwa's 12.7 % hides districts from 1.8 % up to Hangu at 37.7 % and Kurram at 36.1 %. Sindh and Balochistan look uniformly near zero, which conceals that most districts there are exactly zero while a few have small positive shares.

## Q4. Focus district: Sanghar

**4.1** Share = **0.0 %** (weighted share of households receiving foreign remittances), households in the file = **165**, Fisher–Jenks class = **1** (lowest; the class covering 0 – 2.75 %).

**4.2 Does a zero mean no household receives money from abroad? (≤ 80 words)**
No. It says that none of the 165 sampled households reported foreign remittances. That is a sample result, not a census count. With about 145 effective households after weighting, the 95 % interval still reaches roughly 2.6 %, so some Sanghar households may well receive money from abroad. Reporting errors and the survey's reference period matter too. For Sanghar the sample is reasonably large, so the true share is probably low, but not provably zero.

## Q5. Critique and redesign

**Three weaknesses of my Fisher–Jenks map (Chapter 7 checklist).**
1. *Classification.* The first class covers 0–2.75 % and holds 71 of 126 districts, including all 43 exact zeros. Zero cannot be told apart from a small positive share, and the top two classes (6 and 5 districts) are driven by a few outliers. The break values (2.75, 8.39, 15.84, 25.89) are unrounded and hard to read.
2. *Sample sizes and uncertainty.* District estimates rest on 26 to 706 households (median 133), yet every district is drawn with the same certainty. Only the 7 districts under 50 are hatched, and the hatching hides their colour. Estimates from 52 or 65 households (Nushki, Kurram) look as firm as those from 700.
3. *Area versus people.* Large, thinly populated Balochistan districts dominate the visual weight and the gray "not surveyed" areas draw the eye, while small, populous districts such as the Karachi ones are almost invisible.

**Redesign**

![Figure 3: redesigned dot plot with 95% confidence intervals](figures/fig3_redesign_dotplot_ci.svg)

(`figures/fig3_redesign_dotplot_ci.svg`): the most serious weakness is 1 together with 2, since the map shows a precise colour for what is often a noisy estimate. The figure is a sorted dot plot of all 126 districts with 95 % confidence intervals, dot size proportional to households in the file, small-sample intervals in red, Fisher–Jenks class limits as dashed lines and Sanghar marked.

**What it shows and what it gives up (≤ 150 words).**
The redesign shows how uncertain each estimate is, which the map hides. Many intervals are wide and overlap the neighbouring class limits, so the finer ordering of districts, and sometimes their class, is not reliable. It shows that a zero is not one thing: of the 43 zero districts, 22 have an upper bound above 5 %, and Sherani (26 households) reaches 20.7 %, whereas Sanghar's zero is tighter (up to 2.6 %). It also shows that the highest shares (Hangu, Kurram) are the least precise. It gives up geography: you can no longer see that high shares cluster in the north, and the districts are mostly unlabelled. The intervals are also approximate (Wilson interval with Kish effective sample size, ignoring PSU clustering), so they are somewhat too narrow.

---

*Notes: the Google Form numbers are Q1 (126 / 7 / 43), Q3 (12.7, 5.6, 0.3, 0.4) and Q4 (0.0 %, 165 households, class 1). The Fisher–Jenks class depends on the exact breaks above (`mapclassify`, k = 5).*
