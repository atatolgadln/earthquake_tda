"""Stage 3: audit an AFAD catalogue export. The raw file is never modified.
Usage: python3 src/audit_afad.py data_raw/<file>.csv <tag>"""
import hashlib, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

raw_path, tag = sys.argv[1], sys.argv[2]   # optional argv[3], argv[4]: requested start/end
REQ_BOX = {"lat": (35.0, 43.0), "lon": (25.0, 45.0)}   # requested query box
REQ_PERIOD = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("2024-01-01 00:00:00", "2024-12-31 23:59:59")

df = pd.read_csv(raw_path, encoding="utf-8-sig")
rep = {"file": raw_path, "sha256": hashlib.sha256(open(raw_path, "rb").read()).hexdigest(),
       "n_rows": int(len(df)), "columns": list(df.columns)}

df["time"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
df["Type"] = df["Type"].str.strip().str.upper()   # AFAD writes "MW" in some years and "Mw" in others
df["province"] = df["Location"].str.extract(r"\(([^()]*)\)\s*$")[0]   # NOTE: nearest Turkish province, not necessarily the event's location

TR_PROVINCES = set("""Adana Adıyaman Afyonkarahisar Ağrı Amasya Ankara Antalya Artvin Aydın Balıkesir Bilecik Bingöl Bitlis
Bolu Burdur Bursa Çanakkale Çankırı Çorum Denizli Diyarbakır Edirne Elazığ Erzincan Erzurum Eskişehir Gaziantep Giresun
Gümüşhane Hakkari Hatay Isparta Mersin İstanbul İzmir Kars Kastamonu Kayseri Kırklareli Kırşehir Kocaeli Konya Kütahya
Malatya Manisa Kahramanmaraş Mardin Muğla Muş Nevşehir Niğde Ordu Rize Sakarya Samsun Siirt Sinop Sivas Tekirdağ Tokat
Trabzon Tunceli Şanlıurfa Uşak Van Yozgat Zonguldak Aksaray Bayburt Karaman Kırıkkale Batman Şırnak Bartın Ardahan Iğdır
Yalova Karabük Kilis Osmaniye Düzce""".split())
assert len(TR_PROVINCES) == 81
INLAND = ("Marmara Denizi", "Van Gölü", "Hazar Gölü", "Keban Barajı", "Atatürk Barajı", "Karakaya Barajı")
OPEN_SEA = ("Ege Denizi", "Akdeniz", "Karadeniz")


def classify(loc):
    """AFAD location strings: 'District (Province)' for events in Turkey; for other events
    '<place or sea> - [distance km] District (Province)', where the province is only the nearest Turkish one."""
    if pd.isna(loc) or str(loc).strip() in ("", "-"):
        return "unlabelled"
    s = str(loc).strip()
    head = s.split(" - [")[0].strip()
    if s.startswith(INLAND) or "Gölü" in head or "Barajı" in head:
        return "turkey_inland_water"
    if s.startswith(OPEN_SEA):
        return "open_sea"
    if " - [" in s:
        return "foreign_or_unlabelled"
    prov = s[s.rfind("(") + 1:s.rfind(")")] if s.endswith(")") else ""
    if prov not in TR_PROVINCES:          # e.g. 'Larnaca (Güney Kıbrıs Rum Yönetimi)', 'Bayji, Salahaddin (Irak)'
        return "foreign_or_unlabelled"
    return "turkey_land"


df["domain_class"] = df["Location"].map(classify)
rep["checks"] = {
    "unparseable_dates": int(df["time"].isna().sum()),
    "missing_values": {c: int(v) for c, v in df.isna().sum().items() if v},
    "duplicate_event_ids": int(df["EventID"].duplicated().sum()),
    "duplicate_time_location_magnitude": int(df.duplicated(subset=["Date", "Longitude", "Latitude", "Magnitude"]).sum()),
}
rep["coverage"] = {
    "time_first": str(df["time"].min()), "time_last": str(df["time"].max()),
    "requested_period": REQ_PERIOD,
    "lat_range": [float(df.Latitude.min()), float(df.Latitude.max())],
    "lon_range": [float(df.Longitude.min()), float(df.Longitude.max())],
    "requested_box": REQ_BOX,
    "n_provinces": int(df["province"].nunique()),
    "events_per_month": {str(k.date()): int(v) for k, v in df.set_index("time").resample("MS").size().items()},
}
rep["magnitude"] = {
    "types": {k: int(v) for k, v in df["Type"].value_counts().items()},
    "by_type": df.groupby("Type")["Magnitude"].agg(["min", "median", "max"]).round(2).to_dict("index"),
    "resolution": 0.1,
    "n_M>=2.0": int((df.Magnitude >= 2.0).sum()), "n_M>=2.5": int((df.Magnitude >= 2.5).sum()),
    "n_M>=3.0": int((df.Magnitude >= 3.0).sum()),
    "maxc_mode_bin": float(df.Magnitude.round(1).value_counts().idxmax()),
}
rep["domain_class"] = {k: {"n": int((df.domain_class == k).sum()), "n_M>=2.5": int(((df.domain_class == k) & (df.Magnitude >= 2.5)).sum()),
                          "maxc_mode_bin": float(df[df.domain_class == k].Magnitude.round(1).value_counts().idxmax())}
                      for k in sorted(df.domain_class.unique())}
rep["depth"] = {
    "range_km": [float(df.Depth.min()), float(df.Depth.max())],
    "share_depth_exactly_7.00": round(float((df.Depth == 7.0).mean()), 3),
    "share_depth_6.9_to_7.1": round(float(df.Depth.between(6.9, 7.1).mean()), 3),
    "share_depth_lt_30": round(float((df.Depth < 30).mean()), 3),
}

clean = df.rename(columns={"Longitude": "lon", "Latitude": "lat", "Depth": "depth_km", "Rms": "rms",
                           "Type": "mag_type", "Magnitude": "mag", "Location": "location", "EventID": "event_id"})
clean = clean[["event_id", "time", "lat", "lon", "depth_km", "mag", "mag_type", "rms", "location", "province", "domain_class"]]
clean = clean.sort_values("time").reset_index(drop=True)
clean.to_csv(f"data_processed/afad_{tag}_clean.csv", index=False)
json.dump(rep, open(f"tables/afad_{tag}_audit.json", "w"), indent=1, ensure_ascii=False, default=str)

# figures: epicentre map with requested box, monthly counts, frequency–magnitude by type
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
a = ax[0]
a.add_patch(plt.Rectangle((REQ_BOX["lon"][0], REQ_BOX["lat"][0]), REQ_BOX["lon"][1] - REQ_BOX["lon"][0],
                          REQ_BOX["lat"][1] - REQ_BOX["lat"][0], fill=False, ls="--", color="#6b6b66", lw=1))
a.scatter(clean.lon, clean.lat, s=1, color="#8a8a85", label="all events")
big = clean[clean.mag >= 2.5]
a.scatter(big.lon, big.lat, s=4, color="#2a78d6", label="M ≥ 2.5")
a.set_xlim(24, 46); a.set_ylim(34.5, 43.5); a.set_aspect(1 / np.cos(np.radians(39)))
a.set_xlabel("longitude (°E)"); a.set_ylabel("latitude (°N)")
a.set_title("Epicentres; dashed = requested query box", loc="left", fontsize=10)
a.legend(frameon=False, loc="upper left", fontsize=8, markerscale=4)
m = clean.set_index("time").resample("MS").size()
ax[1].bar(range(len(m)), m.values, color="#2a78d6", width=0.8)
ax[1].set_xticks(range(len(m))); ax[1].set_xticklabels([d.strftime("%b") for d in m.index], fontsize=8)
ax[1].set_ylabel("events per month"); ax[1].set_title("Monthly event counts", loc="left", fontsize=10)
bins = np.round(np.arange(0.5, 6.05, 0.1), 1)
for t, c in [("ML", "#2a78d6"), ("MW", "#eb6834")]:
    v = clean[clean.mag_type == t].mag.round(1).value_counts().reindex(bins, fill_value=0)
    ax[2].semilogy(bins, np.where(v.values > 0, v.values, np.nan), "o", ms=3, color=c, label=t)
ax[2].axvline(2.5, color="#6b6b66", ls="--", lw=1)
ax[2].set_xlabel("magnitude"); ax[2].set_ylabel("events per 0.1 bin (log)")
ax[2].set_title("Frequency–magnitude by type", loc="left", fontsize=10); ax[2].legend(frameon=False)
for x in ax:
    for s in ["top", "right"]:
        x.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"figures/afad_{tag}_audit.png", dpi=160)
print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
