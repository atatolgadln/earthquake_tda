"""Ingest one AFAD export: identify its period, check the query settings from the data, store it under a
canonical name, then run audit -> domain -> Mc. Usage: python3 src/ingest.py <uploaded.csv> <tag>
Checks reflect the agreed query: lat 35-43, lon 25-45, no depth filter, magnitude >= 1.0 or none."""
import hashlib, json, shutil, subprocess, sys
import pandas as pd

src, tag = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, encoding="utf-8-sig")
t = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
chk = {
    "rows": int(len(df)),
    "time_first": str(t.min()), "time_last": str(t.max()), "unparseable_dates": int(t.isna().sum()),
    "lat_range": [round(float(df.Latitude.min()), 3), round(float(df.Latitude.max()), 3)],
    "lon_range": [round(float(df.Longitude.min()), 3), round(float(df.Longitude.max()), 3)],
    "depth_min": round(float(df.Depth.min()), 3), "n_depth_lt_1km": int((df.Depth < 1).sum()),
    "mag_min": float(df.Magnitude.min()),
    "duplicate_ids": int(df.EventID.duplicated().sum()), "missing_values": int(df.isna().sum().sum()),
    "types": {k: int(v) for k, v in df.Type.str.upper().value_counts().items()},
}
warn = []
if chk["lon_range"][0] > 25.5 or chk["lon_range"][1] < 44.5: warn.append("longitude range narrower than 25-45")
if chk["lat_range"][0] > 35.5 or chk["lat_range"][1] < 42.0: warn.append("latitude range narrower than expected")
if chk["depth_min"] >= 0.99: warn.append("no events shallower than 1 km: a minimum-depth filter may have been applied")
if chk["mag_min"] > 1.05: warn.append("minimum magnitude above 1.0")
if chk["duplicate_ids"] or chk["missing_values"] or chk["unparseable_dates"]: warn.append("data-quality issue")
chk["warnings"] = warn
dst = f"data_raw/afad_{tag}_raw.csv"
shutil.copyfile(src, dst)
with open("data_raw/CHECKSUMS.txt", "a") as f:
    f.write(f"{hashlib.sha256(open(dst, 'rb').read()).hexdigest()}  {dst}\n")
json.dump(chk, open(f"tables/ingest_{tag}.json", "w"), indent=1)
print(json.dumps(chk, indent=1))
start, end = str(t.min().year) + "-01-01 00:00:00", str(t.max().year) + "-12-31 23:59:59"
for cmd in [["python3", "src/audit_afad.py", dst, tag, start, end], ["python3", "src/domain.py", tag], ["python3", "src/stage4_mc.py", tag]]:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
dom = json.load(open(f"tables/afad_{tag}_domain.json"))
mc = pd.read_csv(f"tables/stage4_mc_{tag}.csv")
d = pd.read_csv(f"data_processed/afad_{tag}_domain.csv"); d = d[d.in_domain]
band = d[(d.mag >= 2.5) & (d.mag < 3.0)].mag_type.value_counts().to_dict()
print(json.dumps({"in_domain": dom["total_in_domain"], "in_domain_M>=2.5": dom["total_in_domain_M>=2.5"],
                  "windows_M>=2.5": {k[7:-7]: v for k, v in dom.items() if k.startswith("window_")},
                  "types_in_2.5-3.0_band": band,
                  "Mc_whole_domain": mc[mc.subset == "whole_domain"][["window", "MAXC+0.2", "GFT90", "GFT95"]].to_dict("records"),
                  "Mc_worst_subset_GFT95": float(mc.GFT95.max())}, indent=1, ensure_ascii=False))
