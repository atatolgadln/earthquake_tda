"""Merge all per-file domain tables into one catalogue (2012-2019). Lead-in 2012-2014 contains M>=4 only."""
import os, pandas as pd
TAGS = ["lead2012-2014", "2015", "2016", "2017", "2018", "2019"]
parts = []
for t in TAGS:
    p = f"data_processed/afad_{t}_domain.csv"
    if not os.path.exists(p) and os.path.exists(f"data_processed/afad_{t}_data_domain.csv"):
        p = f"data_processed/afad_{t}_data_domain.csv"
    d = pd.read_csv(p, parse_dates=["time"])
    d["source_tag"] = t
    parts.append(d)
cat = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
n0 = len(cat)
dups = cat.event_id.duplicated().sum()
cat = cat.drop_duplicates("event_id")
cat["lead_in"] = cat.time < "2015-01-01"
low = (~cat.lead_in) & (cat.mag < 1.0)          # 2024 was downloaded without a magnitude floor; all other years use M >= 1.0
print("dropped M < 1.0 events (harmonising the magnitude floor):", int(low.sum()), cat[low].source_tag.value_counts().to_dict())
cat = cat[~low].reset_index(drop=True)
cat.to_csv("data_processed/afad_2012_2025_catalogue.csv", index=False)
m = cat[~cat.lead_in].set_index("time").resample("MS").size()
print("rows", n0, "duplicate event_ids across files", int(dups), "final", len(cat))
print("months 2015-2025 present:", int((m > 0).sum()), "of", len(m), " min monthly count", int(m.min()), "at", str(m.idxmin().date()))
print(cat.groupby(cat.time.dt.year).size().to_string())
