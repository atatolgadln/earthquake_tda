"""Stage 4: decluster the 2024 catalogue (all events in the box, so that mainshocks just outside the
domain still remove their aftershocks inside it), then restrict to the domain. Usage: python3 src/stage4_decluster.py full2024"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from decluster_gk import decluster, gk_window
tag = sys.argv[1]
df = pd.read_csv(f"data_processed/afad_{tag}_domain.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
t = (df.time - df.time.min()).dt.total_seconds().values / 86400.0
res = {}
for fs in [0.0, 1.0]:
    main, cl = decluster(df.x_km.values, df.y_km.values, t, df.mag.values, fs_time_prop=fs)
    key = "aftershocks_only" if fs == 0 else "aftershocks_and_foreshocks"
    df[f"main_{key}"] = main
    r = {}
    d = df[df.in_domain]
    for w, g in d.groupby(np.where(d.time.dt.month <= 6, "2024-H1", "2024-H2")):
        for thr in [2.5, 3.0]:
            s = g[g.mag >= thr]
            r[f"{w} M>={thr}"] = {"raw": int(len(s)), "declustered": int(s[f"main_{key}"].sum()),
                                  "removed_share": round(1 - s[f"main_{key}"].mean(), 3)}
    res[key] = r
df.to_csv(f"data_processed/afad_{tag}_declustered.csv", index=False)
json.dump(res, open(f"tables/stage4_decluster_{tag}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
