# -*- coding: utf-8 -*-
"""
Queimadas MS — Dashboard (Painel + IA Preditiva)
"""
import io
import os
import math
import warnings
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split
from shapely.geometry import Point

from datetime import datetime, timedelta, timezone

# GeoPandas é opcional (para rótulo por polígonos)
try:
    import geopandas as gpd
    GEOPANDAS_OK = True
except Exception:
    GEOPANDAS_OK = False

# ------------------------------------------------------------------------------
# Configuração
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Queimadas MS — Painel + IA",
    layout="wide",
    page_icon="🔥"
)
warnings.filterwarnings("ignore", category=UserWarning)

# Endpoints
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE  = "https://archive-api.open-meteo.com/v1/archive"
INPE_FOCOS_API      = "https://queimadas.dgi.inpe.br/queimadas/dados-abertos/api/focos"

FIRMS_API_KEY = os.getenv("FIRMS_API_KEY", "b6c94ec58583ac0054651ad5cd924730")
FIRMS_PRODUCTS = ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "MODIS_NRT"]
FIRMS_URL_TEMPLATES = [
    "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{product}/{xmin},{ymin},{xmax},{ymax}/{start}/{end}",
    "https://firms.modaps.eosdis.nasa.gov/api/country/csv/{key}/{product}/BRA/{start}/{end}",
]

# Municípios MS (15)
MUNICIPIOS_MS: Dict[str, Dict[str, float]] = {
    "Campo Grande": {"lat": -20.4697, "lon": -54.6201},
    "Dourados": {"lat": -22.2211, "lon": -54.8056},
    "Três Lagoas": {"lat": -20.7511, "lon": -51.6783},
    "Corumbá": {"lat": -19.0089, "lon": -57.6530},
    "Ponta Porã": {"lat": -22.5294, "lon": -55.7200},
    "Naviraí": {"lat": -23.0626, "lon": -54.1996},
    "Aquidauana": {"lat": -20.4710, "lon": -55.7870},
    "Paranaíba": {"lat": -19.6761, "lon": -51.1909},
    "Coxim": {"lat": -18.5073, "lon": -54.7511},
    "Nova Andradina": {"lat": -22.2331, "lon": -53.3430},
    "Sidrolândia": {"lat": -20.9310, "lon": -54.9618},
    "Maracaju": {"lat": -21.6105, "lon": -55.1678},
    "Jardim": {"lat": -21.4806, "lon": -56.1376},
    "Amambai": {"lat": -23.1047, "lon": -55.2251},
    "São Gabriel do Oeste": {"lat": -19.3933, "lon": -54.5506},
}

# Paletas (classes)
FMA_COLORS = {
    "Sem risco": "#8bc34a",
    "Risco leve": "#ffeb3b",
    "Risco moderado": "#ff9800",
    "Risco severo": "#f44336",
    "N/A": "#9e9e9e",
}
FMAP_COLORS = {
    "Nulo": "#8bc34a",
    "Pequeno": "#cddc39",
    "Médio": "#ffc107",
    "Alto": "#ff7043",
    "Muito Alto": "#d32f2f",
    "N/A": "#9e9e9e",
}
NESTEROV_COLORS = {
    "Nenhum risco": "#8bc34a",
    "Risco pequeno": "#cddc39",
    "Risco médio": "#ffc107",
    "Grande risco": "#ff7043",
    "Altíssimo risco": "#b71c1c",
    "N/A": "#9e9e9e",
}

# ------------------------------------------------------------------------------
# Utilitários
# ------------------------------------------------------------------------------
def _ensure_date_str(x) -> str:
    if isinstance(x, (date, datetime)):
        return pd.to_datetime(x).strftime("%Y-%m-%d")
    return pd.to_datetime(str(x)).strftime("%Y-%m-%d")

def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dlat = p2 - p1; dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlon/2)**2
    return 2*math.atan2(math.sqrt(a), math.sqrt(1-a)) * R

def _sat_vapor_pressure_mb(Tc: float) -> float:
    return 6.112 * math.exp(17.67 * Tc / (Tc + 243.5))

def _legend_chip(label: str, color: str) -> str:
    return f"<span style='display:inline-block;padding:4px 8px;margin:3px;border-radius:999px;background:{color};color:#111;font-weight:600'>{label}</span>"

# ------------------------------------------------------------------------------
# Open-Meteo (clima)
# ------------------------------------------------------------------------------
class WeatherDataFetcher:
    @st.cache_data(ttl=600, show_spinner=False)
    def fetch(_, municipios: Dict[str, Dict[str, float]]):
        out = {}
        for m, c in municipios.items():
            params = {
                "latitude": c["lat"], "longitude": c["lon"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "America/Campo_Grande", "forecast_days": 7,
            }
            try:
                r = requests.get(OPEN_METEO_FORECAST, params=params, timeout=30)
                r.raise_for_status()
                out[m] = r.json()
            except Exception as e:
                warnings.warn(f"Falha clima (forecast) {m}: {e}")
                out[m] = None
        return out

    @st.cache_data(ttl=3600, show_spinner=False)
    def fetch_range(_, municipios: Dict[str, Dict[str, float]], start, end):
        out = {}
        s = _ensure_date_str(start); e = _ensure_date_str(end)
        for m, c in municipios.items():
            params = {
                "latitude": c["lat"], "longitude": c["lon"],
                "start_date": s, "end_date": e,
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "America/Campo_Grande",
            }
            try:
                r = requests.get(OPEN_METEO_ARCHIVE, params=params, timeout=60)
                r.raise_for_status()
                out[m] = r.json()
            except Exception as e:
                warnings.warn(f"Falha clima (archive) {m}: {e}")
                out[m] = None
        return out

def hourly_df(data: Dict[str, Any]) -> pd.DataFrame:
    h = data.get("hourly", {})
    if not h:
        return pd.DataFrame(columns=["time","temp","rh","wind_kmh","precip","date","hour"])
    df = pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "temp": h["temperature_2m"],
        "rh": h["relative_humidity_2m"],
        "wind_kmh": h["wind_speed_10m"],
        "precip": h["precipitation"],
    })
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour
    return df

def daily_df(data: Dict[str, Any]) -> pd.DataFrame:
    d = data.get("daily", {})
    if not d:
        return pd.DataFrame(columns=["date","tmax","tmin","precip_sum"])
    _dates = pd.to_datetime(d["time"]).date
    return pd.DataFrame({
        "date": _dates,
        "tmax": d["temperature_2m_max"],
        "tmin": d["temperature_2m_min"],
        "precip_sum": d["precipitation_sum"],
    })

def at_hour_or_mean(df: pd.DataFrame, field: str, hour=13, fallback="mean") -> float:
    row = df[df["hour"] == hour]
    if not row.empty:
        return float(row[field].iloc[0])
    if fallback == "mean" and not df.empty:
        return float(df[field].mean())
    return float("nan")

# ------------------------------------------------------------------------------
# Índices (FMA, FMA+, Nesterov)
# ------------------------------------------------------------------------------
def _fma_decay_factor(p: float) -> float:
    return 1.0 if p < 2.5 else (0.7 if p < 5 else (0.4 if p < 10 else (0.2 if p < 13 else 0.0)))

def _nesterov_update(G: float, d_t: float, p: float) -> float:
    if p <= 2:  return G + d_t
    if p <= 5:  return G * 0.75 + d_t
    if p <= 8:  return G * 0.50 + d_t
    if p <= 10: return d_t
    return 0.0

def fma_from_series(df_h: pd.DataFrame, df_d: pd.DataFrame) -> Tuple[float, int]:
    if df_h.empty or df_d.empty: return float("nan"), 0
    F, dsc = 0.0, 0
    for d in sorted(df_h["date"].unique()):
        rows = df_h[df_h["date"] == d]
        ur13 = at_hour_or_mean(rows, "rh", 13)
        inc  = 100.0 / max(ur13, 1e-6) if not np.isnan(ur13) else 0.0
        p    = float(df_d.loc[df_d["date"] == d, "precip_sum"].iloc[0]) if (df_d["date"]==d).any() else 0.0
        dec  = _fma_decay_factor(p)
        F    = 0.0 if dec == 0.0 else (F * dec + inc)
        dsc  = dsc + 1 if p < 0.1 else 0
    return F, dsc

def fmap_from_series(df_h: pd.DataFrame, df_d: pd.DataFrame) -> Tuple[float, int]:
    if df_h.empty or df_d.empty: return float("nan"), 0
    F, dsc = 0.0, 0
    for d in sorted(df_h["date"].unique()):
        rows = df_h[df_h["date"] == d]
        ur13 = at_hour_or_mean(rows, "rh", 13)
        vk   = at_hour_or_mean(rows, "wind_kmh", 13); v = (vk or 0.0) / 3.6
        inc  = 0.0 if np.isnan(ur13) else (100.0/max(ur13,1e-6))*math.exp(0.04*v)
        p    = float(df_d.loc[df_d["date"] == d, "precip_sum"].iloc[0]) if (df_d["date"]==d).any() else 0.0
        dec  = _fma_decay_factor(p)
        F    = 0.0 if dec == 0.0 else (F * dec + inc)
        dsc  = dsc + 1 if p < 0.1 else 0
    return F, dsc

def nesterov_from_series(df_h: pd.DataFrame, df_d: pd.DataFrame) -> Tuple[float, int]:
    if df_h.empty or df_d.empty: return float("nan"), 0
    G, dsc = 0.0, 0
    for d in sorted(df_h["date"].unique()):
        rows = df_h[df_h["date"] == d]
        T13  = at_hour_or_mean(rows, "temp", 13)
        H13  = at_hour_or_mean(rows, "rh", 13)
        inc  = 0.0 if (np.isnan(T13) or np.isnan(H13)) else (_sat_vapor_pressure_mb(T13) * (1 - H13/100.0) * T13)
        p    = float(df_d.loc[df_d["date"] == d, "precip_sum"].iloc[0]) if (df_d["date"]==d).any() else 0.0
        G    = _nesterov_update(G, inc, p)
        dsc  = dsc + 1 if p < 0.1 else 0
    return G, dsc

def fma_class(v):
    if pd.isna(v): return "N/A"
    if v <= 3: return "Sem risco"
    if v <= 8: return "Risco leve"
    if v <= 20: return "Risco moderado"
    return "Risco severo"

def fmap_class(v):
    if pd.isna(v): return "N/A"
    if v <= 3: return "Nulo"
    if v <= 8: return "Pequeno"
    if v <= 14: return "Médio"
    if v <= 24: return "Alto"
    return "Muito Alto"

def nesterov_class(v):
    if pd.isna(v): return "N/A"
    if v <= 300: return "Nenhum risco"
    if v <= 500: return "Risco pequeno"
    if v <= 1000: return "Risco médio"
    if v <= 4000: return "Grande risco"
    return "Altíssimo risco"

# ------------------------------------------------------------------------------
# Focos (INPE / FIRMS / CSV local)
# ------------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def get_inpe_focos_data(start_date, end_date, uf="MS") -> pd.DataFrame:
    s = _ensure_date_str(start_date); e = _ensure_date_str(end_date)
    url = f"{INPE_FOCOS_API}?uf={uf}&dataInicial={s}&dataFinal={e}&output=csv"
    try:
        r = requests.get(url, timeout=60); r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
    except Exception as exc:
        warnings.warn(f"Falha ao baixar focos INPE: {exc}")
        return pd.DataFrame(columns=["latitude","longitude","date"])
    cols = {c.lower(): c for c in df.columns}
    lat = cols.get("latitude"); lon = cols.get("longitude")
    dth = cols.get("datahora") or cols.get("data_hora") or cols.get("data")
    if not lat or not lon or not dth:
        return pd.DataFrame(columns=["latitude","longitude","date"])
    out = pd.DataFrame({
        "latitude": pd.to_numeric(df[lat], errors="coerce"),
        "longitude": pd.to_numeric(df[lon], errors="coerce"),
        "date": pd.to_datetime(df[dth], errors="coerce").dt.date,
    })
    return out.dropna(subset=["latitude","longitude","date"]).reset_index(drop=True)

def _bbox_from_municipios(municipios: Dict[str, Dict[str, float]], sel: list, pad_km: float = 60.0):
    if not sel: sel = list(municipios.keys())
    lats = [municipios[m]["lat"] for m in sel if m in municipios]
    lons = [municipios[m]["lon"] for m in sel if m in municipios]
    if not lats or not lons:
        return (-60.0, -25.5, -50.0, -17.0)
    pad_deg = pad_km / 111.0
    return (min(lons)-pad_deg, min(lats)-pad_deg, max(lons)+pad_deg, max(lats)+pad_deg)

def _normalize_firms_csv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["latitude","longitude","date"])
    cols = {c.lower(): c for c in df.columns}
    lat = cols.get("latitude") or cols.get("lat")
    lon = cols.get("longitude") or cols.get("lon")
    d1  = cols.get("acq_date") or cols.get("date") or cols.get("data") or cols.get("acqdate")
    if not lat or not lon or not d1:
        return pd.DataFrame(columns=["latitude","longitude","date"])
    out = pd.DataFrame({
        "latitude": pd.to_numeric(df[lat], errors="coerce"),
        "longitude": pd.to_numeric(df[lon], errors="coerce"),
        "date": pd.to_datetime(df[d1], errors="coerce").dt.date,
    })
    return out.dropna(subset=["latitude","longitude","date"]).reset_index(drop=True)

@st.cache_data(ttl=1800, show_spinner=False)
def get_firms_focos_bbox(start_date, end_date, municipios: Dict[str, Dict[str, float]], sel: list) -> pd.DataFrame:
    s = _ensure_date_str(start_date); e = _ensure_date_str(end_date)
    xmin, ymin, xmax, ymax = _bbox_from_municipios(municipios, sel, pad_km=60.0)
    frames = []
    for product in FIRMS_PRODUCTS:
        ok = False
        for tpl in FIRMS_URL_TEMPLATES:
            url = tpl.format(
                key=FIRMS_API_KEY, product=product,
                xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, start=s, end=e
            )
            try:
                r = requests.get(url, timeout=90)
                if r.status_code != 200 or not r.text or "HTML" in r.text[:200].upper():
                    continue
                df_raw = pd.read_csv(io.StringIO(r.text))
                df_norm = _normalize_firms_csv(df_raw)
                if not df_norm.empty:
                    df_norm = df_norm[
                        (df_norm["longitude"]>=xmin)&(df_norm["longitude"]<=xmax)&
                        (df_norm["latitude"] >=ymin)&(df_norm["latitude"] <=ymax)
                    ]
                    if not df_norm.empty:
                        frames.append(df_norm); ok = True; break
            except Exception:
                continue
        if ok:
            continue
    if not frames:
        return pd.DataFrame(columns=["latitude","longitude","date"])
    df_all = pd.concat(frames, ignore_index=True)
    return df_all.drop_duplicates(subset=["latitude","longitude","date"]).reset_index(drop=True)

@st.cache_data(show_spinner=False)
def load_local_reference_csv(file_or_path) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_or_path) if isinstance(file_or_path, str) else pd.read_csv(file_or_path)
    except Exception:
        return pd.DataFrame(columns=["latitude","longitude","date"])
    cols = {c.lower(): c for c in df.columns}
    lat = cols.get("lat") or cols.get("latitude")
    lon = cols.get("lon") or cols.get("longitude")
    dth = cols.get("data_pas") or cols.get("datahora") or cols.get("date") or cols.get("data")
    if not lat or not lon or not dth:
        return pd.DataFrame(columns=["latitude","longitude","date"])
    out = pd.DataFrame({
        "latitude": pd.to_numeric(df[lat], errors="coerce"),
        "longitude": pd.to_numeric(df[lon], errors="coerce"),
        "date": pd.to_datetime(df[dth], errors="coerce").dt.date,
    })
    return out.dropna(subset=["latitude","longitude","date"]).reset_index(drop=True)

def get_fire_points_combined(date_from, date_to, municipios, sel_muns, local_df: pd.DataFrame=None):
    df_inpe  = get_inpe_focos_data(date_from, date_to, uf="MS")
    df_firms = get_firms_focos_bbox(date_from, date_to, municipios, sel_muns)
    frames = []
    if df_inpe is not None and not df_inpe.empty:  tmp=df_inpe.copy();  tmp["src"]="INPE";  frames.append(tmp)
    if df_firms is not None and not df_firms.empty: tmp=df_firms.copy(); tmp["src"]="FIRMS"; frames.append(tmp)
    if local_df is not None and not local_df.empty:
        d0 = pd.to_datetime(date_from).date(); d1 = pd.to_datetime(date_to).date()
        tmp = local_df[(local_df["date"]>=d0)&(local_df["date"]<=d1)].copy()
        if not tmp.empty: tmp["src"]="LOCAL"; frames.append(tmp)
    if not frames:
        return pd.DataFrame(columns=["latitude","longitude","date","src"])
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates(subset=["latitude","longitude","date"]).reset_index(drop=True)

# ------------------------------------------------------------------------------
# Rotulagem por polígono (GeoPandas) + tolerância de data | fallback centróide+raio
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_municipios_gdf(path_or_url: str, nome_coluna: str) -> "gpd.GeoDataFrame":
    if not GEOPANDAS_OK:
        raise RuntimeError("geopandas não está disponível no ambiente.")
    gdf = gpd.read_file(path_or_url)
    if nome_coluna not in gdf.columns:
        raise ValueError(f"Coluna '{nome_coluna}' não encontrada no arquivo.")
    gdf = gdf.to_crs(4326)
    gdf = gdf.rename(columns={nome_coluna: "municipio"})[["municipio","geometry"]].copy()
    gdf["municipio"] = gdf["municipio"].astype(str).str.strip()
    return gdf

def _explode_date_with_tolerance(df: pd.DataFrame, date_col: str, tol_days: int) -> pd.DataFrame:
    if tol_days <= 0:
        out = df.rename(columns={date_col: "date"})[["municipio","date"]]
        out["date"] = pd.to_datetime(out["date"]).dt.date
        return out
    def _win(d):
        d = pd.to_datetime(d).date()
        return [d + timedelta(k) for k in range(-tol_days, tol_days+1)]
    out = df.copy()
    out["__dates__"] = out[date_col].apply(_win)
    out = out.drop(columns=[date_col]).explode("__dates__").rename(columns={"__dates__":"date"})[["municipio","date"]]
    out["date"] = pd.to_datetime(out["date"]).dt.date
    return out

def label_by_polygon_with_tolerance(
    df_points: pd.DataFrame,
    gdf_municipios: "gpd.GeoDataFrame",
    date_from, date_to,
    date_tolerance_days: int = 1,
) -> pd.DataFrame:
    start = pd.to_datetime(date_from).date(); end = pd.to_datetime(date_to).date()
    all_days = pd.date_range(start, end, freq="D").date
    base = pd.MultiIndex.from_product([gdf_municipios["municipio"].tolist(), all_days],
                                      names=["municipio","date"])
    df_base = pd.DataFrame(index=base).reset_index()

    if df_points is None or df_points.empty:
        df_base["focos"]=0; df_base["y"]=0; return df_base

    pts = df_points.dropna(subset=["latitude","longitude"]).copy()
    if pts.empty:
        df_base["focos"]=0; df_base["y"]=0; return df_base

    pts["geometry"] = [Point(xy) for xy in zip(pts["longitude"], pts["latitude"])]
    gdf_pts = gpd.GeoDataFrame(pts, geometry="geometry", crs=4326)

    j = gpd.sjoin(gdf_pts[["date","geometry"]], gdf_municipios[["municipio","geometry"]],
                  how="inner", predicate="within").dropna(subset=["date"]).copy()
    j["date"] = pd.to_datetime(j["date"]).dt.date
    j = j[(j["date"]>=start)&(j["date"]<=end)][["municipio","date"]]

    j_tol = _explode_date_with_tolerance(j, "date", date_tolerance_days)
    df_counts = j_tol.groupby(["municipio","date"]).size().reset_index(name="focos")

    out = df_base.merge(df_counts, on=["municipio","date"], how="left")
    out["focos"] = pd.to_numeric(out["focos"], errors="coerce").fillna(0).astype(int)
    out["y"] = (out["focos"] > 0).astype(int)
    return out

def label_by_centroid_radius(
    df_points: pd.DataFrame,
    municipios: Dict[str, Dict[str, float]],
    date_from, date_to, max_km: float = 20.0,
) -> pd.DataFrame:
    start = pd.to_datetime(date_from).date(); end = pd.to_datetime(date_to).date()
    all_days = pd.date_range(start, end, freq="D").date
    base = pd.MultiIndex.from_product([list(municipios.keys()), all_days], names=["municipio","date"])
    df_base = pd.DataFrame(index=base).reset_index()
    if df_points is None or df_points.empty:
        df_base["focos"]=0; df_base["y"]=0; return df_base
    muni_list = [(m, c["lat"], c["lon"]) for m, c in municipios.items()]
    assign: List[Tuple[str, date]] = []
    for _, r in df_points.iterrows():
        lat, lon, d = float(r["latitude"]), float(r["longitude"]), pd.to_datetime(r["date"]).date()
        if not (start <= d <= end): continue
        best_m, best_km = None, 1e9
        for m, mlat, mlon in muni_list:
            dist = _haversine_km(lat, lon, mlat, mlon)
            if dist < best_km: best_km, best_m = dist, m
        if best_m and best_km <= max_km:
            assign.append((best_m, d))
    if assign:
        df_counts = pd.DataFrame(assign, columns=["municipio","date"])\
                      .groupby(["municipio","date"]).size().reset_index(name="focos")
    else:
        df_counts = pd.DataFrame(columns=["municipio","date","focos"])
    out = df_base.merge(df_counts, on=["municipio","date"], how="left")
    out["focos"] = pd.to_numeric(out["focos"], errors="coerce").fillna(0).astype(int)
    out["y"] = (out["focos"] > 0).astype(int)
    return out

# ------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------
def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    out = df.sort_values(["municipio","date"]).copy()
    for k in [1,3,7,14]:
        out[f"precip_sum_lag{k}"] = out.groupby("municipio")["precip_sum"].shift(1).rolling(k, min_periods=1).sum()
    out["dry_days"] = 0
    for m, g in out.groupby("municipio"):
        cnt = 0; idxs = list(g.index)
        for i, idx in enumerate(idxs):
            prev = np.nan if i==0 else out.loc[idxs[i-1], "precip_sum"]
            cnt = cnt+1 if (np.isnan(prev) or prev<0.1) else 0
            out.at[idx, "dry_days"] = cnt
    return out

def vpd_hpa(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    es = 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))
    ea = es * (rh / 100.0)
    return es - ea

def add_rolling_and_time_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    out = df.sort_values(["municipio","date"]).copy()
    out["vpd13"] = vpd_hpa(out["temp13"].astype(float), out["rh13"].astype(float))
    for k in [3,7,14]:
        out[f"temp13_mean{k}"] = out.groupby("municipio")["temp13"].shift(1).rolling(k, min_periods=1).mean()
        out[f"rh13_min{k}"]   = out.groupby("municipio")["rh13"].shift(1).rolling(k, min_periods=1).min()
        out[f"wind13_max{k}"] = out.groupby("municipio")["wind13"].shift(1).rolling(k, min_periods=1).max()
        out[f"vpd_mean{k}"]   = out.groupby("municipio")["vpd13"].shift(1).rolling(k, min_periods=1).mean()
    for lag in [1,3,7]:
        for col in ["fma_day","fmap_day","nesterov_day"]:
            if col in out.columns:
                out[f"{col}_lag{lag}"] = out.groupby("municipio")[col].shift(lag)
    dts = pd.to_datetime(out["date"]); doy = dts.dt.dayofyear.astype(float)
    out["doy_sin"] = np.sin(2*np.pi*doy/365.25); out["doy_cos"] = np.cos(2*np.pi*doy/365.25)
    return out.fillna(0.0)

# ------------------------------------------------------------------------------
# Montagem do dataset (rótulo + clima + features)
# ------------------------------------------------------------------------------
def _features_for_day(df_h: pd.DataFrame, df_d: pd.DataFrame, d) -> Dict[str, float]:
    try: d_norm = pd.to_datetime(d).date()
    except Exception: d_norm = d
    rows = df_h[df_h["date"] == d_norm]
    T13 = at_hour_or_mean(rows, "temp", 13)
    H13 = at_hour_or_mean(rows, "rh", 13)
    W13 = at_hour_or_mean(rows, "wind_kmh", 13)
    p_row = df_d.loc[df_d["date"] == d_norm, "precip_sum"]
    Psum = float(p_row.iloc[0]) if len(p_row) else 0.0
    df_h_day = df_h[df_h["date"] == d_norm]; df_d_day = df_d[df_d["date"] == d_norm]
    fma_d,_  = fma_from_series(df_h_day, df_d_day)
    fmap_d,_ = fmap_from_series(df_h_day, df_d_day)
    nest_d,_ = nesterov_from_series(df_h_day, df_d_day)
    return {
        "temp13": float(T13) if not np.isnan(T13) else np.nan,
        "rh13": float(H13) if not np.isnan(H13) else np.nan,
        "wind13": float(W13) if not np.isnan(W13) else 0.0,
        "precip_sum": float(Psum),
        "fma_day": float(fma_d) if not np.isnan(fma_d) else 0.0,
        "fmap_day": float(fmap_d) if not np.isnan(fmap_d) else 0.0,
        "nesterov_day": float(nest_d) if not np.isnan(nest_d) else 0.0,
    }

def get_training_dataframe(
    date_from, date_to,
    municipios: Dict[str, Dict[str, float]],
    sel_muns: list,
    use_polygons: bool,
    gdf_muns: "gpd.GeoDataFrame" = None,
    date_tol_days: int = 1,
    radius_km: float = 20.0,
    local_df: pd.DataFrame = None,
) -> pd.DataFrame:
    if sel_muns is None or len(sel_muns) == 0:
        sel_muns = list(municipios.keys())
    focos = get_fire_points_combined(date_from, date_to, municipios, sel_muns, local_df=local_df)

    if use_polygons and GEOPANDAS_OK and gdf_muns is not None:
        df_label = label_by_polygon_with_tolerance(focos, gdf_muns, date_from, date_to, date_tolerance_days=date_tol_days)
        df_label = df_label[df_label["municipio"].isin(sel_muns)].copy()
    else:
        df_label = label_by_centroid_radius(focos, {m: municipios[m] for m in sel_muns},
                                            date_from, date_to, max_km=radius_km)

    wx = WeatherDataFetcher().fetch_range({m: municipios[m] for m in sel_muns}, date_from, date_to)
    feat_rows = []
    for m in df_label["municipio"].unique():
        data_json = wx.get(m)
        if not data_json: continue
        df_h = hourly_df(data_json); df_d = daily_df(data_json)
        for d in df_label[df_label["municipio"] == m]["date"].unique():
            feats = _features_for_day(df_h, df_d, d); feats.update({"municipio": m, "date": pd.to_datetime(d).date()})
            feat_rows.append(feats)
    df_feat = pd.DataFrame(feat_rows)

    if not df_label.empty: df_label["date"] = pd.to_datetime(df_label["date"]).dt.date
    if not df_feat.empty:  df_feat["date"]  = pd.to_datetime(df_feat["date"]).dt.date
    df_out = pd.merge(df_label, df_feat, on=["municipio","date"], how="left")
    df_out = add_lag_features(df_out)
    df_out = add_rolling_and_time_features(df_out)
    return df_out.sort_values(["municipio","date"]).reset_index(drop=True)

# ------------------------------------------------------------------------------
# Treino Random Forest + busca de limiar (F1) + PR-curve
# ------------------------------------------------------------------------------
def _eval_with_threshold(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel() if cm.size==4 else (0,0,0,0)
    acc  = accuracy_score(y_true, y_pred)
    fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    return acc, fpr, prec, rec, cm

def train_random_forest_with_probs(df: pd.DataFrame):
    """
    Treina Random Forest com divisão aleatória estratificada (sem split temporal explícito).
    """
    if df.empty:
        return (None,)*9
    base_cols = [
        "temp13","rh13","wind13","precip_sum",
        "precip_sum_lag1","precip_sum_lag3","precip_sum_lag7","precip_sum_lag14",
        "dry_days","vpd13",
        "temp13_mean3","temp13_mean7","temp13_mean14",
        "rh13_min3","rh13_min7","rh13_min14",
        "wind13_max3","wind13_max7","wind13_max14",
        "vpd_mean3","vpd_mean7","vpd_mean14",
        "fma_day","fmap_day","nesterov_day",
        "fma_day_lag1","fma_day_lag3","fma_day_lag7",
        "fmap_day_lag1","fmap_day_lag3","fmap_day_lag7",
        "nesterov_day_lag1","nesterov_day_lag3","nesterov_day_lag7",
        "doy_sin","doy_cos",
    ]
    feature_cols = [c for c in base_cols if c in df.columns]
    if not feature_cols:
        return (None,)*9
    X = df[feature_cols].fillna(0.0).values
    y = df["y"].astype(int).values

    # Split aleatório estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, shuffle=True, stratify=y
    )

    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        y_prob = np.zeros_like(y_test, dtype=float)
        return None, 0.0, 0.0, np.array([[0,0],[0,0]]), 0.0, 0.0, 0.5, y_test, y_prob

    clf = RandomForestClassifier(
        n_estimators=400, max_depth=None, random_state=42,
        class_weight="balanced_subsample", n_jobs=-1
    )
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:,1]

    grid = np.linspace(0.05, 0.95, 19)
    def _f1(p, r): return (2*p*r)/(p+r+1e-9)
    best = (0.50, 0.0); best_metrics = (0,0,0,0, np.array([[0,0],[0,0]]))
    for thr in grid:
        acc, fpr, prec, rec, cm = _eval_with_threshold(y_test, y_prob, thr)
        f1 = _f1(prec, rec)
        if f1 > best[1]:
            best = (thr, f1); best_metrics = (acc, fpr, prec, rec, cm)

    best_thr = float(best[0])
    acc, fpr, prec, rec, cm = best_metrics
    return clf, acc, fpr, cm, prec, rec, best_thr, y_test, y_prob

# ------------------------------------------------------------------------------
# Painel (Resumo, Mapa com camadas, Séries 24h, Ranking horizontal, Tabela)
# ------------------------------------------------------------------------------
def _class_and_color(indice: str, valor: float):
    if indice == "FMA":
        c = fma_class(valor);  return c, FMA_COLORS.get(c, "#9e9e9e")
    if indice == "FMA+":
        c = fmap_class(valor); return c, FMAP_COLORS.get(c, "#9e9e9e")
    c = nesterov_class(valor); return c, NESTEROV_COLORS.get(c, "#9e9e9e")

def compute_registry_from_data(dados_all, municipios):
    registros = {}
    for m, data in dados_all.items():
        if not data:
            continue
        try:
            df_h = hourly_df(data)
            df_d = daily_df(data)

            cur = (data.get("current") or {})
            temp = float(cur.get("temperature_2m") or float("nan"))
            rh   = float(cur.get("relative_humidity_2m") or float("nan"))   # %
            wind = float(cur.get("wind_speed_10m") or 0.0)                  # km/h
            precip_now = float(cur.get("precipitation") or 0.0)

            # Índices: FMA, FMA+ (fmap) e Nesterov — calculados sobre a série diária/horária do período carregado
            fma_val, dsc      = fma_from_series(df_h, df_d)
            fmap_val, _       = fmap_from_series(df_h, df_d)
            nesterov_val, _   = nesterov_from_series(df_h, df_d)

            registros[m] = {
                "coords": {"lat": municipios[m]["lat"], "lon": municipios[m]["lon"]},
                "fma": fma_val,
                "fma_class": fma_class(fma_val),
                "fma_plus": fmap_val,
                "fma_plus_class": fmap_class(fmap_val),
                "nesterov": nesterov_val,
                "nesterov_class": nesterov_class(nesterov_val),
                "temp": temp,
                "rh": rh,
                "wind_kmh": wind,
                "precip_now": precip_now,
                "dry_days": dsc,
            }
        except Exception as e:
            warnings.warn(f"Falha registro {m}: {e}")
    return registros

def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Controles")
        municipios = list(MUNICIPIOS_MS.keys())
        sel = st.multiselect("Municípios", municipios,
                             default=["Campo Grande","Dourados","Três Lagoas","Corumbá"])
        indice = st.selectbox("Índice de risco", ["FMA","FMA+","Nesterov"], index=0)
        st.divider()
        st.subheader("🗺️ Mapa — Camadas")
        show_risk = st.checkbox("Risco (índice selecionado)", value=True)
        show_fires = st.checkbox("Focos reais (INPE/FIRMS)", value=True)
        fires_days = st.slider("Janela dos focos (dias)", 1, 14, 3, 1, help="Período passado para sumarizar focos no mapa.")
        st.divider()
        st.subheader("🤖 Rotulagem (IA)")
        use_polygons = st.checkbox("Usar polígonos (recomendado)", value=GEOPANDAS_OK)
        shp_path  = st.text_input("Arquivo GeoJSON/SHP (municípios MS)", value="", placeholder="ex.: data/MS_Municipios_2023.zip")
        shp_name  = st.text_input("Nome da coluna do município", value="municipio")
        date_tol  = st.number_input("Tolerância de data (dias)", 0, 7, 1)
        st.divider()
        atualizar = st.button("🔄 Atualizar clima / limpar cache")
    return sel, indice, atualizar, use_polygons, shp_path, shp_name, date_tol, show_risk, show_fires, fires_days

def render_header_summary(reg: Dict[str, Any]):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(f"🕒 Última atualização: **{datetime.now().strftime('%d/%m/%Y %H:%M')}**")
    with col2:
        st.info(f"🧭 Municípios monitorados: **{len(reg):,}**")
    with col3:
        st.info("📡 Dados em tempo real (Open-Meteo, INPE, FIRMS)")

def render_legend(indice: str):
    color_map = FMA_COLORS if indice=="FMA" else (FMAP_COLORS if indice=="FMA+" else NESTEROV_COLORS)
    chips = "".join(_legend_chip(k, v) for k, v in color_map.items() if k != "N/A")
    with st.expander("Legenda de classes"):
        st.markdown(chips, unsafe_allow_html=True)

def render_metrics(reg: Dict[str, Any], sel, indice: str):
    st.subheader("📊 Indicadores de Risco (municípios selecionados)")
    if not reg:
        st.info("Sem dados para exibir.")
        return
    itens = sel or list(reg.keys())
    cols = st.columns(min(4, max(1, len(itens))))
    for i, m in enumerate(itens):
        if m not in reg:
            continue
        with cols[i % len(cols)]:
            r = reg[m]
            val = r["fma"] if indice=="FMA" else (r["fma_plus"] if indice=="FMA+" else r["nesterov"])
            klass, color = _class_and_color(indice, val)
            tooltip = f"{klass} • Dias sem chuva: {r['dry_days']} • Temp13? ver séries"
            st.markdown(f"**{m}**")
            st.metric(f"{indice}", f"{val:.1f}" if indice!="Nesterov" else f"{val:.0f}", help=tooltip)
            st.markdown(f"<div style='height:6px;background:{color};border-radius:4px;'></div>", unsafe_allow_html=True)

def _risk_points_df(reg: Dict[str, Any], indice: str) -> pd.DataFrame:
    rows = []
    for m, v in reg.items():
        # escolha do valor conforme o índice selecionado
        if indice == "FMA":
            valor = v.get("fma", np.nan)
        elif indice == "FMA+":
            valor = v.get("fma_plus", np.nan)
        else:
            valor = v.get("nesterov", np.nan)

        klass, _ = _class_and_color(indice, valor)
        rows.append({
            "município": m,
            "lat": v["coords"]["lat"],
            "lon": v["coords"]["lon"],
            "classe": klass,
            "valor": float(valor),
            "dry_days": int(v.get("dry_days", 0)),
            "UR_atual": float(v.get("rh", np.nan)),
            "Vento_atual": float(v.get("wind_kmh", np.nan)),
        })
    return pd.DataFrame(rows)


def render_map_layers(reg: Dict[str, Any], indice: str,
                      show_risk: bool, show_fires: bool, fires_days: int, sel):
    if not reg:
        return

    # Paleta conforme o índice + DF com 1 ponto por município
    color_map = FMA_COLORS if indice == "FMA" else (FMAP_COLORS if indice == "FMA+" else NESTEROV_COLORS)
    df_risk = _risk_points_df(reg, indice)

    fig = go.Figure()

    # Camada: risco por município (pontos coloridos por classe)
    if show_risk and not df_risk.empty:
        for classe, color in color_map.items():
            if classe == "N/A":
                continue
            sub = df_risk[df_risk["classe"] == classe]
            if sub.empty:
                continue

            # customdata: município, valor, classe, dias sem chuva, UR, vento
            customdata = np.column_stack([
                sub["município"].astype(str).values,
                sub["valor"].astype(float).values,
                sub["classe"].astype(str).values,
                sub["dry_days"].astype(int).values,
                sub["UR_atual"].astype(float).values,
                sub["Vento_atual"].astype(float).values,
            ])

            fig.add_trace(go.Scattermapbox(
                lat=sub["lat"].values,
                lon=sub["lon"].values,
                mode="markers",
                marker=dict(
                    size=np.clip(sub["valor"].astype(float).values, 8, 22) if indice != "Nesterov" else 12,
                    color=color,
                    opacity=0.90
                ),
                name=f"Risco — {classe}",
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"{indice}: %{{customdata[1]:.1f}}<br>"
                    "Classe: %{customdata[2]}<br>"
                    "Dias sem chuva: %{customdata[3]}<br>"
                    "UR atual: %{customdata[4]:.0f}% • Vento: %{customdata[5]:.0f} km/h"
                    "<extra></extra>"
                ),
            ))

    # Camada: focos reais (INPE/FIRMS) — últimos N dias
    if show_fires:
        df_focos = pd.DataFrame(columns=["latitude","longitude","date"])
        try:
            end_dt = datetime.now().date()
            start_dt = end_dt - timedelta(days=fires_days - 1)
            sel_muns = sel if sel else list(MUNICIPIOS_MS.keys())
            tmp = get_fire_points_combined(start_dt, end_dt, MUNICIPIOS_MS, sel_muns, local_df=None)
            if tmp is not None and not tmp.empty:
                df_focos = tmp.copy()
        except Exception as e:
            st.warning(f"Falha ao obter focos: {e}")

        if not df_focos.empty:
            fig.add_trace(go.Scattermapbox(
                lat=df_focos["latitude"].values,
                lon=df_focos["longitude"].values,
                mode="markers",
                marker=dict(size=10, color="#b71c1c", symbol="triangle-up", opacity=0.65),
                name=f"Focos reais (últimos {fires_days}d)",
                customdata=pd.to_datetime(df_focos["date"]),
                hovertemplate="Foco real<br>Data: %{customdata|%d/%m/%Y}<extra></extra>"
            ))

    # Layout do mapa (mapbox)
    fig.update_layout(
        mapbox=dict(style="open-street-map", center=dict(lat=-20.9, lon=-54.9), zoom=5.0),
        margin=dict(l=0, r=0, t=10, b=30),
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)
    st.divider()

def render_charts_24h(dados_all: Dict[str, Any], sel):
    st.markdown("### ⏱️ Séries Temporais (24h)")
    if not sel:
        st.info("Selecione ao menos um município.")
        return
    tabs = st.tabs(sel)
    for i, m in enumerate(sel):
        data = dados_all.get(m)
        if not data:
            tabs[i].warning("Sem dados climáticos.")
            continue
        df_h = hourly_df(data)
        with tabs[i]:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_h["time"], y=df_h["temp"], name="Temperatura (°C)", mode="lines"))
            fig.add_trace(go.Scatter(x=df_h["time"], y=df_h["rh"],   name="Umidade (%)",     mode="lines", yaxis="y2"))
            fig.add_trace(go.Scatter(x=df_h["time"], y=df_h["wind_kmh"], name="Vento (km/h)", mode="lines", yaxis="y3"))
            fig.update_layout(
                title=m,
                xaxis=dict(title="Hora"),
                yaxis=dict(title="Temperatura (°C)"),
                yaxis2=dict(title="Umidade (%)", overlaying='y', side='right', position=0.96),
                yaxis3=dict(title="Vento (km/h)", overlaying='y', side='right', anchor='free', position=1.0),
                height=340,
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)

def render_ranking_horizontal(reg: Dict[str, Any], indice: str, top_n: int = 5):
    if not reg:
        return
    rows = []
    for m, v in reg.items():
        if indice == "FMA":
            valor = float(v.get("fma", np.nan))
        elif indice == "FMA+":
            valor = float(v.get("fma_plus", np.nan))
        else:
            valor = float(v.get("nesterov", np.nan))
        klass, _ = _class_and_color(indice, valor)
        rows.append({"Município": m, "Valor": valor, "Classe": klass, "Dias sem chuva": int(v.get("dry_days", 0))})

    df = pd.DataFrame(rows).sort_values("Valor", ascending=False).head(top_n)
    color_map = FMA_COLORS if indice == "FMA" else (FMAP_COLORS if indice == "FMA+" else NESTEROV_COLORS)

    fig = px.bar(
        df.sort_values("Valor", ascending=True),
        x="Valor", y="Município",
        color="Classe", orientation="h",
        color_discrete_map=color_map, text="Valor",
        title=f"🎯 Top {top_n} — Maior risco ({indice})"
    )
    fig.update_xaxes(range=[0, float(df["Valor"].max()) * 1.18])  # 18% de folga à direita
    fig.update_traces(
        textposition="outside",
        texttemplate="%{x:.1f}",
        cliponaxis=False  # evita cortar texto fora do eixo
    )

    fig.update_traces(
        customdata=np.column_stack([df["Classe"].astype(str).values, df["Dias sem chuva"].astype(int).values]),
        hovertemplate="<b>%{y}</b><br>Índice: %{x:.1f}<br>Classe: %{customdata[0]}<br>Dias sem chuva: %{customdata[1]}<extra></extra>",
        texttemplate="%{x:.1f}",
        textposition="outside"
    )

    # legenda fora (embaixo), mais margem inferior e esquerda maior para rótulos
    fig.update_layout(
        height=420,
        template="plotly_white",
        xaxis_title="Índice",
        yaxis_title="",
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
        margin=dict(l=90, r=60, t=50, b=80)
    )
    st.plotly_chart(fig, use_container_width=True)

def render_table(reg: Dict[str, Any]):
    if not reg: 
        return
    rows = []
    for m, v in reg.items():
        rows.append({
            "Município": m,
            "FMA": v.get("fma", float("nan")),
            "Classe FMA": v.get("fma_class", "N/A"),
            "FMA+": v.get("fma_plus", float("nan")),
            "Classe FMA+": v.get("fma_plus_class", "N/A"),
            "Nesterov": v.get("nesterov", float("nan")),
            "Classe Nesterov": v.get("nesterov_class", "N/A"),
            "Dias sem chuva": v.get("dry_days", 0),
        })
    df = pd.DataFrame(rows).set_index("Município")
    st.subheader("📋 Tabela (valores e classes)")
    st.dataframe(df, use_container_width=True)

# ------------------------------------------------------------------------------
# RUN (app)
# ------------------------------------------------------------------------------
def run():
    st.title("🔥 Monitoramento de Risco de Queimadas")
    st.caption("Mato Grosso do Sul - Brasil | Dados climáticos: Open-Meteo | Focos de calor: INPE + FIRMS")

    sel, indice, atualizar, use_polygons, shp_path, shp_name, date_tol, show_risk, show_fires, fires_days = render_sidebar()

    # Clima para o Painel
    fetcher = WeatherDataFetcher()
    if atualizar:
        st.cache_data.clear()
    data_all = fetcher.fetch(MUNICIPIOS_MS)
    reg = compute_registry_from_data(data_all, MUNICIPIOS_MS)

    # Resumo/Legenda
    render_header_summary(reg)
    render_legend(indice)

    tab_painel, tab_ia = st.tabs(["📌 Painel", "🤖 IA Preditiva"])

    # =====================  PAINEL  =====================
    with tab_painel:
        render_metrics(reg, sel, indice)

        # Mapa com camadas + Ranking horizontal
        c1, c2 = st.columns([2,1])
        with c1:
            st.markdown("### 🗺️ Mapa de Risco de Queimadas")
            render_map_layers(reg, indice, show_risk, show_fires, fires_days, sel)
        with c2:
            st.subheader("📊 Ranking")
            top_n = st.slider("Qtd. no ranking", 3, 10, 5, 1)
            render_ranking_horizontal(reg, indice, top_n=top_n)

        # Séries 24h + Tabela
        render_charts_24h(data_all, sel)
        render_table(reg)

    # ================= IA PREDITIVA =====================
    with tab_ia:
        st.markdown("### 🧪 Treinamento com focos reais (INPE + FIRMS + CSV Local)")
        c1, c2, c3 = st.columns([1,1,1])
        with c1:
            d_ini = st.date_input("Início", value=date(2023,1,1))
        with c2:
            d_fim = st.date_input("Fim", value=date(2025,1,1))
        with c3:
            raio = st.slider("Raio (fallback centróide → município) [km]", 5, 50, 20, 1)

        # (REMOVIDO) Split temporal — agora sempre usa split aleatório estratificado

        up = st.file_uploader("Opcional) CSV local de focos (ex.: focos_br_ms_ref_2024.csv)", type=["csv"])
        local_df = load_local_reference_csv(up) if up else None

        # carrega GDF para rótulo por polígono
        gdf_muns = None
        if use_polygons and GEOPANDAS_OK and shp_path.strip():
            try:
                gdf_muns = load_municipios_gdf(shp_path.strip(), shp_name.strip())
                st.caption(f"Polígonos carregados: {len(gdf_muns):,}")
            except Exception as e:
                st.warning(f"Não foi possível carregar o arquivo de polígonos: {e}")
                gdf_muns = None

        if st.button("📥 Baixar & Treinar"):
            try:
                df_dataset = get_training_dataframe(
                    d_ini, d_fim, MUNICIPIOS_MS,
                    sel_muns=sel if sel else list(MUNICIPIOS_MS.keys()),
                    use_polygons=use_polygons and (gdf_muns is not None),
                    gdf_muns=gdf_muns, date_tol_days=date_tol,
                    radius_km=raio, local_df=local_df,
                )
                st.caption(f"Amostras geradas: {len(df_dataset):,}")
                st.dataframe(df_dataset.head(15))

                # treino SEM split temporal
                clf, acc, fpr, cm, prec, rec, best_thr, y_test, y_prob = train_random_forest_with_probs(df_dataset)
                if clf is None:
                    st.warning("Apenas uma classe no período/seleção — exibindo baseline.")
                ap = average_precision_score(y_test, y_prob) if (y_test is not None and y_prob is not None) else 0.0
                st.success(
                    f"Acurácia: **{(acc or 0):.3f}** | Precisão: **{(prec or 0):.3f}** | "
                    f"Recall: **{(rec or 0):.3f}** | Taxa de FP: **{(fpr or 0):.3f}** | "
                    f"AUC-PR: **{ap:.3f}** | Limiar ótimo (F1): **{(best_thr or 0.5):.2f}**"
                )
                if cm is not None:
                    st.markdown("**Matriz de confusão (melhor F1, labels=[0,1])**")
                    st.dataframe(pd.DataFrame(cm, index=[0,1], columns=[0,1]))

                # PR-curve + slider de threshold
                if (y_prob is not None) and (y_test is not None) and (len(y_prob)>0):
                    pr_prec, pr_rec, pr_thr = precision_recall_curve(y_test, y_prob)
                    thr = pr_thr
                    prec_curve = pr_prec[:-1]; rec_curve = pr_rec[:-1]
                    f1_curve = (2*prec_curve*rec_curve)/(prec_curve+rec_curve+1e-9)

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=thr, y=prec_curve, name="Precisão", mode="lines"))
                    fig.add_trace(go.Scatter(x=thr, y=rec_curve,  name="Recall",   mode="lines"))
                    fig.add_trace(go.Scatter(x=thr, y=f1_curve,   name="F1",       mode="lines"))
                    fig.update_layout(
                        title="Precisão / Recall / F1 × Threshold",
                        xaxis_title="Threshold", yaxis_title="Valor", template="plotly_white",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    th_user = st.slider("Threshold de decisão (override)", 0.0, 1.0, float(best_thr or 0.5), 0.01)
                    acc_u, fpr_u, prec_u, rec_u, cm_u = _eval_with_threshold(y_test, y_prob, th_user)
                    st.info(
                        f"**Threshold selecionado:** {th_user:.2f}  |  "
                        f"Acurácia: {acc_u:.3f}  •  Precisão: {prec_u:.3f}  •  Recall: {rec_u:.3f}  •  Taxa de FP: {fpr_u:.3f}"
                    )
                    st.markdown("**Matriz de confusão (limiar selecionado)**")
                    st.dataframe(pd.DataFrame(cm_u, index=[0,1], columns=[0,1]))

                # (opcional) download do dataset
                csv_bytes = df_dataset.to_csv(index=False).encode("utf-8")
                st.download_button("Baixar dataset (CSV)", data=csv_bytes, file_name="dataset_ms.csv", mime="text/csv")

            except Exception as e:
                st.error("Erro ao coletar/treinar.")
                st.exception(e)

    st.markdown("---")
    st.caption("Desenvolvido com Python • Open-Meteo • NASA FIRMS • INPE/BDQueimadas — Índices: FMA / FMA+ / Nesterov")

if __name__ == "__main__":
    try:
        run()
    except Exception as e:
        st.error("Falha geral ao executar o app.")
        st.exception(e)


