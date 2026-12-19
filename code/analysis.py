"""
ECO346 Assignment 4 (Fall 2026, Section B) - foreign remittances across Pakistan's districts
Registration number: FA24-BED-088  ->  N = 88, k = ((88-1) mod 126) + 1 = 88  ->  Sanghar (dist_code 319)

Run:  python code/analysis.py        (needs pandas numpy geopandas mapclassify matplotlib requests)
Everything is read straight from the course repository (no local copies).
"""
import io, os, sys, warnings
import numpy as np, pandas as pd, geopandas as gpd, requests
import mapclassify as mc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
warnings.filterwarnings("ignore")

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = os.path.join(ROOT, "figures"), os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

REG_N = 88
K = ((REG_N - 1) % 126) + 1
SRC = "Source: PBS, PSLM 2019-20 (household file, survey-weighted by hhweight)"
PROJ_TXT = "Projection: Albers equal-area conic (std. parallels 25N/35N, central meridian 69.5E)"
ALBERS = ("+proj=aea +lat_1=25 +lat_2=35 +lat_0=30 +lon_0=69.5 +x_0=0 +y_0=0 "
          "+datum=WGS84 +units=m +no_defs")
plt.rcParams.update({"svg.fonttype": "path", "font.family": "DejaVu Sans", "font.size": 9})

def get(path):
    r = requests.get(BASE + path, timeout=120); r.raise_for_status()
    return io.BytesIO(r.content)

# ------------------------------------------------------------------ read data
hh = pd.read_csv(get("pslm_hh_subset.csv"))
codes = pd.read_csv(get("geo/pslm2019_district_codes.csv"))
geo = gpd.read_file(get("geo/pak_districts_pslm2019.gpkg"))

focus = codes.iloc[K - 1]
FOCUS_CODE, FOCUS_NAME = int(focus.dist_code), focus.pslm_name.title()
print(f"k = {K}; focus district = {FOCUS_NAME} ({FOCUS_CODE})")

# ------------------------------------------------------------------ Q1
hh["recv"] = np.where(hh.hh_inc_remit_for.isna(), np.nan, (hh.hh_inc_remit_for > 0).astype(float))
valid = hh.dropna(subset=["recv"])

def wshare(g):  # survey-weighted share (%) among households with a non-missing value
    return 100 * np.average(g.recv, weights=g.hhweight)

def kish_neff(g):
    return g.hhweight.sum() ** 2 / (g.hhweight ** 2).sum()

dist = codes.set_index("dist_code").copy()
dist["n_hh_file"] = hh.groupby("dist_code").size()            # households in the file
dist["n_valid"] = valid.groupby("dist_code").size()           # with non-missing remittance value
dist["share"] = valid.groupby("dist_code").apply(wshare)
dist["n_eff"] = valid.groupby("dist_code").apply(kish_neff)
assert (dist.n_hh_file == dist.n_households).all()
dist["small_n"] = dist.n_hh_file < 50
dist["zero"] = dist.share == 0

gj = geo.merge(dist.reset_index()[["dist_code", "share", "n_hh_file", "n_valid", "n_eff", "small_n", "zero"]],
               on="dist_code", how="left")
gj["has_value"] = gj.share.notna()
gj["small_n"] = gj.small_n.fillna(False).astype(bool)
q1 = dict(units=len(gj), with_value=int(gj.has_value.sum()), no_value=int((~gj.has_value).sum()),
          lt50=int(dist.small_n.sum()), zero=int(dist.zero.sum()),
          missing_hh=int(hh.recv.isna().sum()))
print("Q1", q1)
print("Not surveyed units:", gj.loc[~gj.has_value, "district"].tolist())

# ------------------------------------------------------------------ Q2
x = dist.share.values
qp = np.quantile(x, [.2, .4, .6, .8, 1.0])
print("Quantile (5-class) breaks:", np.round(qp, 4))
try:
    qc = mc.Quantiles(x, k=5); print("mapclassify Quantiles ->", len(qc.bins), "bins", np.round(qc.bins, 4), qc.counts)
except Exception as e:
    print("Quantiles error", e)

fj = mc.FisherJenks(x, k=5)
FJ_BINS = np.array(fj.bins)
print("Fisher-Jenks upper bounds:", np.round(FJ_BINS, 4), "counts", fj.counts)

# own classification: exact zero = own class; 4 quantile classes of the non-zero districts
nz = x[x > 0]
own_inner = np.quantile(nz, [.25, .5, .75])
OWN_BINS = np.r_[0.0, own_inner, x.max()]
print("Own classification upper bounds:", np.round(OWN_BINS, 4), "n non-zero =", len(nz))

def own_class(s):
    if pd.isna(s): return np.nan
    if s == 0: return 0
    return 1 + int(np.searchsorted(OWN_BINS[1:], s, side="left"))
def fj_class(s):
    return np.nan if pd.isna(s) else int(np.searchsorted(FJ_BINS, s, side="left"))
gj["own_cls"] = gj.share.map(own_class)
gj["fj_cls"] = gj.share.map(fj_class)
dist["own_cls"] = dist.share.map(own_class); dist["fj_cls"] = dist.share.map(fj_class)
print("Own class counts:", dist.own_cls.value_counts().sort_index().to_dict())
print("FJ class counts:", dist.fj_cls.value_counts().sort_index().to_dict())

# ------------------------------------------------------------------ Q3
pmap = geo.dropna(subset=["dist_code"]).set_index("dist_code").pslm_prov.astype(int)
hh["pslm_prov"] = hh.dist_code.map(pmap)
assert (hh.pslm_prov == hh.prov_code).all()
PROV = {1: "Khyber Pakhtunkhwa", 2: "Punjab (incl. Islamabad)", 3: "Sindh", 4: "Balochistan"}
v2 = hh.dropna(subset=["recv"])
prov = v2.groupby("pslm_prov").apply(wshare).rename("share").to_frame()
prov["name"] = prov.index.map(PROV)
prov["n_hh"] = hh.groupby("pslm_prov").size()
print("Provincial shares:\n", prov.round(3))
dist["pslm_prov"] = dist.index.map(pmap)
within = dist.groupby("pslm_prov").share.agg(["min", "median", "max", "count"])
print("District spread within province:\n", within.round(2))
for p, g in dist.groupby("pslm_prov"):
    pshare = prov.loc[p, "share"]
    g = g.assign(gap=g.share - pshare)
    print(PROV[p], "| largest gaps:", g.reindex(g.gap.abs().sort_values(ascending=False).index).head(4)[["pslm_name", "share", "n_hh_file", "gap"]].round(1).values.tolist())

# ------------------------------------------------------------------ plotting helpers
RAMP = ["#f1eef6", "#bdc9e1", "#74a9cf", "#2b8cbe", "#045a8d"]   # 5-class sequential blues (same on every map)
GRAY = "#bdbdbd"
gp = gj.to_crs(ALBERS)
prov_geo = (gp[gp.has_value].assign(pslm_prov=lambda d: d.pslm_prov.astype(int))
            .dissolve(by="pslm_prov")[["geometry"]].join(prov))

def fmt(v): return f"{v:.1f}"

def draw_map(ax, frame, cls_col, title, note_small=True, label_unsurveyed=True, hatch_units=None):
    frame.loc[frame[cls_col].isna()].plot(ax=ax, color=GRAY, edgecolor="white", linewidth=.3)
    for c in range(5):
        sub = frame.loc[frame[cls_col] == c]
        if len(sub): sub.plot(ax=ax, color=RAMP[c], edgecolor="white", linewidth=.3)
    if hatch_units is not None and len(hatch_units):
        hatch_units.plot(ax=ax, facecolor="none", edgecolor="#d7301f", hatch="////", linewidth=0)
        hatch_units.boundary.plot(ax=ax, color="#d7301f", linewidth=.7)
    if label_unsurveyed:
        un = frame.loc[frame[cls_col].isna()]
        for _, r in un.iterrows():
            p = r.geometry.representative_point()
            ax.annotate("not surveyed", (p.x, p.y), ha="center", va="center", fontsize=5.5,
                        color="#222", style="italic", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.55))
    ax.set_axis_off(); ax.set_title(title, fontsize=9.5, loc="left", fontweight="bold")

def legend_items(labels, counts=None, small=True):
    h = [Patch(facecolor=RAMP[i], edgecolor="#888", linewidth=.4,
               label=labels[i] + (f"  (n={counts[i]})" if counts is not None else "")) for i in range(len(labels))]
    h.append(Patch(facecolor=GRAY, edgecolor="#888", linewidth=.4, label="Not surveyed (no data)"))
    if small:
        h.append(Patch(facecolor="white", edgecolor="#d7301f", hatch="////", label="< 50 households in file"))
    return h

own_labels = ["0 (exactly zero)", f"> 0 to {fmt(OWN_BINS[1])}", f"{fmt(OWN_BINS[1])} to {fmt(OWN_BINS[2])}",
              f"{fmt(OWN_BINS[2])} to {fmt(OWN_BINS[3])}", f"{fmt(OWN_BINS[3])} to {fmt(OWN_BINS[4])}"]
fj_lo = np.r_[0.0, FJ_BINS[:-1]]
fj_labels = [f"{fmt(fj_lo[i])} to {fmt(FJ_BINS[i])}" for i in range(5)]
own_counts = [int((dist.own_cls == i).sum()) for i in range(5)]
fj_counts = [int((dist.fj_cls == i).sum()) for i in range(5)]
small_geo = gp[gp.small_n]
fx = gp.loc[gp.dist_code == FOCUS_CODE]

def mark_focus(ax, frame_row):
    ax.plot(*frame_row.geometry.iloc[0].representative_point().xy, marker="*", ms=9, mfc="yellow", mec="k", mew=.7)

# ------------------------------------------------------------------ Fig 1: own vs Fisher-Jenks (Q2.2)
fig, axes = plt.subplots(1, 2, figsize=(13, 7.2))
draw_map(axes[0], gp, "own_cls", "A. Own classification: zero as its own class\n+ quartiles of the non-zero districts", hatch_units=small_geo)
draw_map(axes[1], gp, "fj_cls", "B. Fisher-Jenks natural breaks (k = 5)", hatch_units=small_geo)
for a in axes: mark_focus(a, fx)
l1 = axes[0].legend(handles=legend_items(own_labels, own_counts), title="% of households receiving\nforeign remittances (districts)",
                    loc="upper left", fontsize=7.5, title_fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.93))
l2 = axes[1].legend(handles=legend_items(fj_labels, fj_counts), title="% of households receiving\nforeign remittances (districts)",
                    loc="upper left", fontsize=7.5, title_fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.93))
fig.suptitle("Share of households receiving foreign remittances, 2019-20 (%), by district - PSLM 2019-20, PBS",
             fontsize=12, fontweight="bold", x=0.03, ha="left")
fig.text(0.03, 0.025, f"{SRC}. Excludes households with a missing value.\nYellow star = focus district ({FOCUS_NAME}). "
         f"Gray = not surveyed (Gilgit-Baltistan, Azad Jammu and Kashmir, five Balochistan districts). {PROJ_TXT}.",
         fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(os.path.join(FIG, "fig1_own_vs_fisher_jenks.svg")); plt.close(fig)

# ------------------------------------------------------------------ Fig 2: province vs district on one scale (Q3.2)
gp["prov_cls_dummy"] = gp.own_cls
prov_geo["cls"] = prov_geo.share.map(own_class)
un = gp.loc[~gp.has_value].copy(); un["cls"] = np.nan
pm = pd.concat([prov_geo.reset_index()[["geometry", "cls", "share", "name"]], un[["geometry", "cls"]]], ignore_index=True)
pm = gpd.GeoDataFrame(pm, geometry="geometry", crs=gp.crs)
fig, axes = plt.subplots(1, 2, figsize=(13, 7.2))
draw_map(axes[0], pm, "cls", "A. Province (4 provinces, Islamabad with Punjab)")
draw_map(axes[1], gp, "own_cls", "B. District (126 PSLM districts)", hatch_units=small_geo)
for _, r in prov_geo.iterrows():
    p = r.geometry.representative_point()
    axes[0].annotate(f"{ {1:'KP',2:'Punjab',3:'Sindh',4:'Balochistan'}[r.name] }\n{r['share']:.1f}%", (p.x, p.y), ha="center", va="center",
                     fontsize=7.5, fontweight="bold", color="white" if r.cls >= 3 else "#111")
axes[0].legend(handles=legend_items(own_labels, small=False), title="% of households receiving\nforeign remittances",
               loc="upper left", fontsize=7.5, title_fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.93))
axes[1].legend(handles=legend_items(own_labels, own_counts), title="% of households receiving\nforeign remittances",
               loc="upper left", fontsize=7.5, title_fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.93))
fig.suptitle("Share of households receiving foreign remittances, 2019-20 (%): province vs district, one common scale - PSLM 2019-20, PBS",
             fontsize=11.5, fontweight="bold", x=0.03, ha="left")
fig.text(0.03, 0.025, f"{SRC}. Same five class breaks and palette on both maps.\nGray = not surveyed (the five unsurveyed Balochistan districts are not part of the Balochistan province value). {PROJ_TXT}.", fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(os.path.join(FIG, "fig2_province_vs_district.svg")); plt.close(fig)

# ------------------------------------------------------------------ Fig 3: redesign (Q5) - sorted dot plot with 95% CI
z = 1.96
def wilson(p, n):
    p = p / 100
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * max(c - h, 0), 100 * min(c + h, 1)
ci = dist.apply(lambda r: wilson(r.share, r.n_eff), axis=1, result_type="expand"); ci.columns = ["lo", "hi"]
dist = dist.join(ci)
d = dist.sort_values(["share", "n_hh_file"]).reset_index()
d["rank"] = np.arange(len(d))
fig, ax = plt.subplots(figsize=(13, 6.6))
for _, r in d.iterrows():
    col = RAMP[int(r.fj_cls)] if r.fj_cls > 0 else "#9ecae1"
    ax.plot([r["rank"]] * 2, [r.lo, r.hi], color="#999" if not r.small_n else "#d7301f", lw=1.0 if not r.small_n else 1.4, zorder=1)
ax.scatter(d["rank"], d.share, c=[["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"][int(c)] for c in d.fj_cls],
           s=np.clip(d.n_hh_file / 6, 8, 90), edgecolor="k", linewidth=.3, zorder=2)
fr = d[d.dist_code == FOCUS_CODE].iloc[0]
ax.scatter([fr["rank"]], [fr.share], s=130, marker="*", c="yellow", edgecolor="k", zorder=3)
ax.annotate(f"{FOCUS_NAME}: 0.0%, n = {int(fr.n_hh_file)}\n95% CI up to {fr.hi:.1f}%", (fr["rank"], fr.share),
            xytext=(fr["rank"] + 8, 17), fontsize=8, arrowprops=dict(arrowstyle="-", color="k", lw=.6))
for nm in d.nlargest(4, "share").pslm_name.tolist() + ["lahore", "karachi central"]:
    r = d[d.pslm_name == nm].iloc[0]
    ax.annotate(nm.title(), (r["rank"], r.hi), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7)
for b in FJ_BINS[:-1]:
    ax.axhline(b, color="#ccc", lw=.6, ls="--", zorder=0)
ax.text(len(d) - .5, FJ_BINS[0] + .3, "Fisher-Jenks class limits (map B)", ha="right", fontsize=7, color="#777")
nz0 = int(dist.zero.sum())
ax.axvspan(-1, nz0 - .5, color="#f7f7f7", zorder=0)
ax.text(nz0 / 2 - .5, 34, f"{nz0} districts with a\nsample share of exactly 0", ha="center", fontsize=8, color="#444")
ax.set_xlim(-1.5, len(d)); ax.set_ylim(-1, 52)
ax.set_xlabel("126 PSLM districts, sorted by estimated share (no geography)")
ax.set_ylabel("% of households receiving foreign remittances")
ax.spines[["top", "right"]].set_visible(False)
ax.set_xticks([])
ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="#3182bd", mec="k", ms=6, label="Estimate (dot size ~ households in file)"),
                   plt.Line2D([], [], color="#999", label="95% confidence interval"),
                   plt.Line2D([], [], color="#d7301f", lw=1.6, label="Interval, district with < 50 households"),
                   plt.Line2D([], [], marker="*", ls="", mfc="yellow", mec="k", ms=11, label=f"Focus district ({FOCUS_NAME})")],
          loc="upper left", fontsize=7.5, frameon=False, bbox_to_anchor=(0.0, 0.72))
ax.set_title("Share of households receiving foreign remittances, 2019-20 (%), with 95% intervals - PSLM 2019-20, PBS",
             fontsize=11.5, fontweight="bold", loc="left")
fig.text(0.07, 0.02, f"{SRC}. Dot colour darkens with Fisher-Jenks class. Wilson 95% interval using Kish effective sample size (weights only; ignores PSU clustering,\n"
         "so intervals are somewhat too narrow). 7 map units (GB, AJK, 5 Balochistan districts) were not surveyed and are not shown.", fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(FIG, "fig3_redesign_dotplot_ci.svg")); plt.close(fig)

# ------------------------------------------------------------------ outputs
out = dist.reset_index()[["dist_code", "pslm_name", "pslm_prov", "n_hh_file", "n_valid", "share", "n_eff", "lo", "hi", "own_cls", "fj_cls", "small_n", "zero"]]
out.to_csv(os.path.join(RES, "district_shares.csv"), index=False)
prov.to_csv(os.path.join(RES, "province_shares.csv"))
fr = dist.loc[FOCUS_CODE]
print(f"\nFOCUS {FOCUS_NAME}: share={fr.share:.4f}%, n_hh={int(fr.n_hh_file)}, n_eff={fr.n_eff:.1f}, FJ class (1=lowest)={int(fr.fj_cls)+1}, "
      f"Wilson 95% CI=({fr.lo:.2f},{fr.hi:.2f}), own class={int(fr.own_cls)}")
print("Zero-share district with smallest/largest n:", dist[dist.zero].n_hh_file.min(), dist[dist.zero].n_hh_file.max())
print("Zero districts with n>=50:", int((dist.zero & ~dist.small_n).sum()))
