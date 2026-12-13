"""Stage 4: Mc per six-month window, whole domain and regional subsets. Usage: python3 src/stage4_mc.py full2024"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mc import summary, gft, maxc
tag = sys.argv[1]
df = pd.read_csv(f"data_processed/afad_{tag}_domain.csv", parse_dates=["time"])
d = df[df.in_domain].copy()
d["window"] = d.time.dt.year.astype(str) + np.where(d.time.dt.month <= 6, "-H1", "-H2")
d["region"] = np.select([d.domain_class == "open_sea", d.lon < 32, d.lon < 38], ["sea (≤50 km)", "west (<32°E)", "central (32–38°E)"], "east (≥38°E)")
res = {}
for w, g in d.groupby("window"):
    res[w] = {"whole_domain": summary(g.mag.values)}
    for r, h in g.groupby("region"):
        res[w][r] = summary(h.mag.values, boot=False)
res["whole_year"] = {"whole_domain": summary(d.mag.values)}
json.dump(res, open(f"tables/stage4_mc_{tag}.json", "w"), indent=1, ensure_ascii=False)
rows = []
for w, v in res.items():
    for r, s in v.items():
        rows.append({"window": w, "subset": r, **{k: s.get(k) for k in ["n", "MAXC", "MAXC+0.2", "GFT90", "GFT95", "MAXC_boot_sd", "GFT90_boot_sd", "b_at_MAXC+0.2"]}})
t = pd.DataFrame(rows); t.to_csv(f"tables/stage4_mc_{tag}.csv", index=False); print(t.to_string(index=False))
