"""Adım 1a: Ham günlük AIS JSON dosyalarını temizleyip Parquet'e çevirir.

Çıktılar:
  data/processed/traffic/ais_YYYY-MM-DD.parquet  -> tüm gemilerin temiz konumları
  data/processed/vessels_static.parquet          -> gün x gemi statik bilgileri

Temizlik kuralları (AIS standardı):
  sog > 40      -> NaN (102.3 = mevcut değil; 40 kn üstü hatalı kabul)
  cog >= 360    -> NaN (360 = mevcut değil)
  heading >= 360 -> NaN (511 = mevcut değil)
  rot_raw == -128 -> NaN (mevcut değil)
  lat/lon geçersiz veya bölge dışı -> satır atılır
  aynı ts tekrarı -> ilk kayıt tutulur
  0 olan boy/genişlik/su çekimi/gemi tipi -> NaN

Kullanım: .venv/bin/python -I scripts/clean_ais.py data/raw/ais data/processed
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BBOX = (40.90, 41.35, 28.90, 29.30)  # lat_min, lat_max, lon_min, lon_max


def _nz(x):
    return np.nan if x in (None, 0) else x


def clean_day(path: Path, out_dir: Path):
    d = json.loads(path.read_text())
    date = d["date"]
    rows, static = [], []
    for v in d["vessels"]:
        tid = v["track_id"]
        static.append({
            "date": date, "track_id": tid,
            "ship_type": _nz(v.get("ship_type")), "ais_class": v.get("ais_class"),
            "a": v.get("a"), "b": v.get("b"), "c": v.get("c"), "d": v.get("d"),
            "length_m": _nz(v.get("length_m")), "beam_m": _nz(v.get("beam_m")),
            "draft_m": _nz(v.get("draft_m")), "n_raw": len(v["positions"]),
        })
        for p in v["positions"]:
            rows.append((tid, p["ts"], p["lat"], p["lon"], p["sog"], p["cog"],
                         p["heading"], p["rot_raw"], p["rot_deg_min"]))
    df = pd.DataFrame(rows, columns=["track_id", "ts", "lat", "lon", "sog", "cog",
                                     "heading", "rot_raw", "rot_deg_min"])
    n0 = len(df)
    for c in ["lat", "lon", "sog", "cog", "heading", "rot_raw", "rot_deg_min"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    lat_min, lat_max, lon_min, lon_max = BBOX
    df = df[df.lat.between(lat_min, lat_max) & df.lon.between(lon_min, lon_max)]
    df.loc[df.sog > 40, "sog"] = np.nan  # 102.3=yok; 40 kn üstü fiziksel olarak hatalı
    df.loc[df.cog >= 360, "cog"] = np.nan
    df.loc[df.heading >= 360, "heading"] = np.nan
    bad_rot = df.rot_raw == -128
    df.loc[bad_rot, ["rot_raw", "rot_deg_min"]] = np.nan
    df = (df.sort_values(["track_id", "ts"])
            .drop_duplicates(["track_id", "ts"], keep="first"))
    df["track_id"] = df.track_id.astype("int32")
    df["ts"] = df.ts.astype("int64")
    df.to_parquet(out_dir / "traffic" / f"ais_{date}.parquet", index=False)
    stats = {
        "date": date, "vessels": len(d["vessels"]), "rows_raw": n0, "rows_clean": len(df),
        "sog_na": int(df.sog.isna().sum()), "cog_na": int(df.cog.isna().sum()),
        "heading_na": int(df.heading.isna().sum()), "rot_na": int(df.rot_raw.isna().sum()),
    }
    return pd.DataFrame(static), stats


def main(raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    (out_dir / "traffic").mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("ais_*.json"))
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(clean_day, files, [out_dir] * len(files)))
    static = pd.concat([r[0] for r in res], ignore_index=True)
    static.to_parquet(out_dir / "vessels_static.parquet", index=False)
    stats = pd.DataFrame([r[1] for r in res])
    stats.to_csv(out_dir / "daily_quality.csv", index=False)
    print(stats.to_string(index=False, max_rows=10))
    print("TOPLAM:", stats[["rows_raw", "rows_clean", "heading_na", "rot_na"]].sum().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
