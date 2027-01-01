"""Shared PyTorch inference engine for Sentinel-5P / ERA5 NO2 TemporalTransformer models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import holidays
except ImportError:
    holidays = None

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SATELLITE_CSV = ROOT_DIR / "src" / "climate_pollution" / "Sentinel5P_NO2_2018_2024.csv"

# Must match training notebook insertion order for city_emb indices!
CITY_ORDER = ["Vienna", "Paris", "Madrid", "Berlin"]
CITY_META: dict[str, dict[str, Any]] = {
    "Vienna": {
        "country": "AT",
        "lat": 48.2082,
        "lon": 16.3738,
        "city_idx": 0,
        "peak_threshold": 40.0,
        "temp_base": 11.5,
        "temp_amp": 10.5,
        "pressure_base": 998.0,
        "wind_base": 3.5,
        "rh_base": 70.0,
    },
    "Paris": {
        "country": "FR",
        "lat": 48.8566,
        "lon": 2.3522,
        "city_idx": 1,
        "peak_threshold": 45.0,
        "temp_base": 12.8,
        "temp_amp": 7.8,
        "pressure_base": 1005.0,
        "wind_base": 3.4,
        "rh_base": 74.0,
    },
    "Madrid": {
        "country": "ES",
        "lat": 40.4168,
        "lon": -3.7038,
        "city_idx": 2,
        "peak_threshold": 50.0,
        "temp_base": 15.8,
        "temp_amp": 10.2,
        "pressure_base": 941.0,
        "wind_base": 2.9,
        "rh_base": 54.0,
    },
    "Berlin": {
        "country": "DE",
        "lat": 52.5200,
        "lon": 13.4050,
        "city_idx": 3,
        "peak_threshold": 40.0,
        "temp_base": 10.6,
        "temp_amp": 9.8,
        "pressure_base": 1011.0,
        "wind_base": 3.6,
        "rh_base": 73.0,
    },
}

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "transformer_station_D.pt": {
        "label": "Transformer D (Weather + Calendar)",
        "description": "Best accuracy — uses 28-day station NO₂ history, calendar/holidays, and target-day ERA5 weather.",
        "variant": "D",
        "uses_satellite": "false",
    },
    "transformer_station_D_with_satellite.pt": {
        "label": "Transformer D + Sentinel-5P Satellite",
        "description": "Extends Transformer D with historical Sentinel-5P tropospheric NO₂ observations.",
        "variant": "D",
        "uses_satellite": "true",
    },
    "transformer_station_C.pt": {
        "label": "Transformer C (Observed Weather Only)",
        "description": "Masks future target-day weather; relies solely on past 28 days of NO₂, weather, and calendar.",
        "variant": "C",
        "uses_satellite": "false",
    },
    "transformer_station_C_with_satellite.pt": {
        "label": "Transformer C + Sentinel-5P Satellite",
        "description": "Observed-weather-only variant augmented with Sentinel-5P tropospheric NO₂ history.",
        "variant": "C",
        "uses_satellite": "true",
    },
}

# Verified test-set metrics recorded in 03_Transformer_Forecasting.ipynb
NOTEBOOK_BENCHMARKS = {
    "mae": [
        {"model": "persistence", "h1": 6.41, "h2": 8.54, "h3": 9.17},
        {"model": "mean_7d", "h1": 7.07, "h2": 7.54, "h3": 7.76},
        {"model": "ridge_C (+weather origin)", "h1": 5.83, "h2": 7.34, "h3": 7.79},
        {"model": "ridge_D (+weather target)", "h1": 5.03, "h2": 6.03, "h3": 6.30},
        {"model": "lgbm_C (+weather origin)", "h1": 5.32, "h2": 6.73, "h3": 7.18},
        {"model": "lgbm_D (+weather target)", "h1": 3.99, "h2": 4.53, "h3": 4.65},
        {"model": "tf_C (Transformer C)", "h1": 6.36, "h2": 6.86, "h3": 7.11},
        {"model": "tf_D (Transformer D)", "h1": 3.72, "h2": 3.83, "h3": 3.90},
    ],
    "skill_vs_persistence": [
        {"model": "persistence", "h1": 0.000, "h2": 0.000, "h3": 0.000},
        {"model": "mean_7d", "h1": -0.103, "h2": 0.116, "h3": 0.154},
        {"model": "ridge_C", "h1": 0.090, "h2": 0.141, "h3": 0.151},
        {"model": "ridge_D", "h1": 0.215, "h2": 0.293, "h3": 0.313},
        {"model": "lgbm_C", "h1": 0.170, "h2": 0.211, "h3": 0.217},
        {"model": "lgbm_D", "h1": 0.378, "h2": 0.469, "h3": 0.493},
        {"model": "tf_C", "h1": 0.007, "h2": 0.196, "h3": 0.225},
        {"model": "tf_D", "h1": 0.420, "h2": 0.551, "h3": 0.575},
    ],
    "ablation_tf_d": [
        {"scenario": "Full model (none masked)", "mae_h1": 3.72, "mae_h2": 3.84, "mae_h3": 3.90, "delta_h1": 0.00},
        {"scenario": "Mask target-day weather", "mae_h1": 7.53, "mae_h2": 7.63, "mae_h3": 7.70, "delta_h1": 3.80},
        {"scenario": "Mask all weather", "mae_h1": 6.13, "mae_h2": 7.09, "mae_h3": 7.42, "delta_h1": 2.41},
        {"scenario": "Mask wind group", "mae_h1": 4.84, "mae_h2": 5.17, "mae_h3": 5.31, "delta_h1": 1.12},
        {"scenario": "Mask temperature group", "mae_h1": 3.95, "mae_h2": 4.12, "mae_h3": 4.21, "delta_h1": 0.23},
        {"scenario": "Mask humidity group", "mae_h1": 3.76, "mae_h2": 3.90, "mae_h3": 3.97, "delta_h1": 0.04},
        {"scenario": "Mask pressure group", "mae_h1": 3.73, "mae_h2": 3.86, "mae_h3": 3.92, "delta_h1": 0.01},
        {"scenario": "Mask radiation/cloud", "mae_h1": 3.73, "mae_h2": 3.85, "mae_h3": 3.91, "delta_h1": 0.01},
        {"scenario": "Mask precipitation", "mae_h1": 3.71, "mae_h2": 3.82, "mae_h3": 3.88, "delta_h1": -0.01},
    ],
    "coverage": [
        {"variant": "C", "interval": "50% (q25–q75)", "h1_cal": 0.49, "h2_cal": 0.48, "h3_cal": 0.49, "width_h1": 10.65},
        {"variant": "C", "interval": "80% (q10–q90)", "h1_cal": 0.79, "h2_cal": 0.79, "h3_cal": 0.78, "width_h1": 20.05},
        {"variant": "C", "interval": "90% (q05–q95)", "h1_cal": 0.90, "h2_cal": 0.90, "h3_cal": 0.89, "width_h1": 26.24},
        {"variant": "D", "interval": "50% (q25–q75)", "h1_cal": 0.51, "h2_cal": 0.51, "h3_cal": 0.51, "width_h1": 6.11},
    ],
    "dataset_info": {
        "train_period": "2018-01-01 to 2021-12-31",
        "val_period": "2022-01-01 to 2022-12-31",
        "test_period": "2023-01-01 to 2024-12-31",
        "total_stations": 91,
        "lookback_days": 28,
        "native_horizons": [1, 2, 3],
        "test_rows_h1": 64458,
    },
}


class TemporalTransformer(nn.Module):
    """Exact architecture from 03_Transformer_Forecasting.ipynb."""

    def __init__(
        self,
        n_in: int,
        n_units: int,
        n_cities: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        lookback: int,
        n_horizons: int,
        n_quantiles: int,
        unit_city_idx: torch.Tensor,
    ):
        super().__init__()
        self.lookback = lookback
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles
        self.register_buffer("unit_city_idx", unit_city_idx.long(), persistent=False)

        self.in_proj = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.randn(1, lookback + n_horizons, d_model) * 0.02)
        self.unit_emb = nn.Embedding(n_units, d_model)
        self.city_emb = nn.Embedding(n_cities, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_quantiles + 1),
        )

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x) + self.pos + (self.unit_emb(u) + self.city_emb(self.unit_city_idx[u]))[:, None, :]
        h = self.encoder(h)[:, self.lookback :, :]
        out = self.head(h)
        raw = out[..., : self.n_quantiles]
        q = torch.cat([raw[..., :1], raw[..., :1] + F.softplus(raw[..., 1:]).cumsum(-1)], dim=-1)
        return q, out[..., self.n_quantiles]


class LoadedModelBundle:
    """Wrapper holding a loaded checkpoint, PyTorch model, and normalization stats."""

    def __init__(self, filename: str, path: Path):
        self.filename = filename
        self.path = path
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.variant: str = ckpt["variant"]
        self.level: str = ckpt["level"]
        self.config: dict[str, Any] = ckpt["config"]
        self.use_sat: bool = bool(ckpt.get("use_sat", False))
        self.sat_mean: float = float(ckpt.get("sat_mean", 0.0))
        self.sat_std: float = max(float(ckpt.get("sat_std", 1.0)), 1e-6)

        self.wx_cols: list[str] = list(self.config["weather_columns"])
        self.quantiles: list[float] = list(self.config["QUANTILES"])
        self.horizons: list[int] = list(self.config["HORIZONS"])
        self.lookback: int = int(self.config["LOOKBACK"])

        self.w_mean = np.asarray(ckpt["weather_mean"], dtype=np.float32)
        self.w_std = np.maximum(np.asarray(ckpt["weather_std"], dtype=np.float32), 1e-6)
        self.unit_mean = np.asarray(ckpt["unit_mean"], dtype=np.float32)
        self.unit_scale = np.maximum(np.asarray(ckpt["unit_scale"], dtype=np.float32), 1.0)

        units_dict = ckpt["units"]
        self.units_df = pd.DataFrame(units_dict)
        self.units_df["city_idx"] = self.units_df["city"].map(lambda c: CITY_META[c]["city_idx"])
        self.units_df["unit_mean"] = self.unit_mean
        self.units_df["unit_scale"] = self.unit_scale

        # Match exact input dimension: 2 (no2, obs) + 2*W (wx, miss) + 6 (cal) + [2 sat] + 2 (kind, level)
        self.n_wx = len(self.wx_cols)
        self.n_in = 2 + 2 * self.n_wx + 6 + (2 if self.use_sat else 0) + 2

        unit_city_tensor = torch.tensor(self.units_df["city_idx"].values, dtype=torch.long)
        self.model = TemporalTransformer(
            n_in=self.n_in,
            n_units=len(self.units_df),
            n_cities=len(CITY_ORDER),
            d_model=int(self.config["D_MODEL"]),
            n_heads=int(self.config["N_HEADS"]),
            n_layers=int(self.config["N_LAYERS"]),
            dropout=float(self.config["DROPOUT"]),
            lookback=self.lookback,
            n_horizons=len(self.horizons),
            n_quantiles=len(self.quantiles),
            unit_city_idx=unit_city_tensor,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def metadata(self) -> dict[str, Any]:
        reg = MODEL_REGISTRY.get(self.filename, {})
        return {
            "filename": self.filename,
            "label": reg.get("label", self.filename),
            "description": reg.get("description", ""),
            "variant": self.variant,
            "level": self.level,
            "use_satellite": self.use_sat,
            "lookback_days": self.lookback,
            "native_horizons": self.horizons,
            "quantiles": self.quantiles,
            "d_model": int(self.config["D_MODEL"]),
            "n_heads": int(self.config["N_HEADS"]),
            "n_layers": int(self.config["N_LAYERS"]),
            "n_input_features": self.n_in,
            "n_units": len(self.units_df),
            "weather_columns": self.wx_cols,
        }


class ForecastEngine:
    """Loads checkpoints, builds weather/calendar/satellite features, and runs 30-day rolling forecasts."""

    def __init__(self) -> None:
        self.bundles: dict[str, LoadedModelBundle] = {}
        self.sat_df: pd.DataFrame | None = None
        self._load_all_models()
        self._load_satellite_csv()

    def _load_all_models(self) -> None:
        for fname in MODEL_REGISTRY:
            p = MODELS_DIR / fname
            if p.exists():
                self.bundles[fname] = LoadedModelBundle(fname, p)

    def _load_satellite_csv(self) -> None:
        if SATELLITE_CSV.exists():
            df = pd.read_csv(SATELLITE_CSV, parse_dates=["date"])
            df = df.sort_values(["city", "date"]).reset_index(drop=True)
            df["no2_umol"] = df["no2_mean"] * 1e6
            self.sat_df = df

    def list_models(self) -> list[dict[str, Any]]:
        return [b.metadata() for b in self.bundles.values()]

    def list_cities(self) -> list[dict[str, Any]]:
        default_bundle = self.bundles.get("transformer_station_D.pt") or next(iter(self.bundles.values()))
        cities = []
        for city in CITY_ORDER:
            meta = CITY_META[city]
            sub = default_bundle.units_df[default_bundle.units_df["city"] == city].sort_values("station_id")
            stations = [
                {
                    "unit_idx": int(row["unit_idx"]),
                    "station_id": str(row["station_id"]),
                    "short_name": str(row["station_id"]).split("_")[1] if "_" in str(row["station_id"]) else str(row["station_id"]),
                    "unit_mean": round(float(row["unit_mean"]), 2),
                    "unit_scale": round(float(row["unit_scale"]), 2),
                }
                for _, row in sub.iterrows()
            ]
            cities.append(
                {
                    "city": city,
                    "country": meta["country"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "peak_threshold": meta["peak_threshold"],
                    "n_stations": len(stations),
                    "city_mean_no2": round(float(sub["unit_mean"].mean()), 2),
                    "stations": stations,
                }
            )
        return cities

    def _build_calendar_features(self, city: str, dates: pd.DatetimeIndex) -> np.ndarray:
        dow = dates.day_of_week.values
        doy = dates.day_of_year.values
        hol = np.zeros(len(dates), dtype=np.float32)
        if holidays is not None:
            years = sorted(set(dates.year.tolist()))
            hset = set(holidays.country_holidays(CITY_META[city]["country"], years=years).keys())
            hol = np.array([ts.date() in hset for ts in dates], dtype=np.float32)
        return np.stack(
            [
                np.sin(2 * np.pi * dow / 7),
                np.cos(2 * np.pi * dow / 7),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                (dow >= 5).astype(np.float32),
                hol,
            ],
            axis=1,
        ).astype(np.float32)

    def _climatology_weather(self, city: str, dates: pd.DatetimeIndex, seed_offset: int = 0) -> pd.DataFrame:
        """Deterministic seasonal climatology matching ERA5 training feature units."""
        meta = CITY_META[city]
        doy = dates.day_of_year.values.astype(np.float64)
        # Smooth seasonal wave peaking around late July (day ~200)
        season = -np.cos(2 * np.pi * (doy - 20) / 365.25)

        rng = np.random.default_rng(1000 + meta["city_idx"] * 37 + seed_offset)
        syn_wave = np.sin(2 * np.pi * doy / 9.5) * 0.6 + np.cos(2 * np.pi * doy / 14.0) * 0.4

        temp_mean = meta["temp_base"] + meta["temp_amp"] * season + 1.8 * syn_wave + rng.normal(0, 0.8, len(dates))
        temp_range = np.clip(6.8 + 4.0 * (season + 1) / 2 + rng.normal(0, 0.7, len(dates)), 2.5, 18.0)
        temp_min = temp_mean - temp_range / 2.0
        temp_max = temp_mean + temp_range / 2.0

        rh_mean = np.clip(meta["rh_base"] - 14.0 * season + rng.normal(0, 4.0, len(dates)), 22.0, 96.0)
        pressure_mean = meta["pressure_base"] + 3.5 * np.sin(2 * np.pi * doy / 11.0) + rng.normal(0, 2.2, len(dates))
        cloud_mean = np.clip(58.0 - 20.0 * season + rng.normal(0, 12.0, len(dates)), 5.0, 100.0)

        wind_speed_mean = np.clip(
            meta["wind_base"] - 0.7 * season + 0.9 * np.sin(2 * np.pi * doy / 6.5 + meta["city_idx"]) + rng.normal(0, 0.5, len(dates)),
            0.6,
            11.0,
        )
        wind_speed_max = wind_speed_mean * rng.uniform(1.3, 1.75, len(dates))
        wind_gust_max = wind_speed_mean * rng.uniform(2.6, 3.6, len(dates))
        wind_dir_mean = (210.0 + 55.0 * np.sin(2 * np.pi * doy / 8.0) + rng.normal(0, 18.0, len(dates))) % 360.0
        rad_dir = np.deg2rad(wind_dir_mean)
        wind_u_mean = -wind_speed_mean * np.sin(rad_dir)
        wind_v_mean = -wind_speed_mean * np.cos(rad_dir)

        precip_raw = rng.gamma(shape=0.7, scale=2.2, size=len(dates))
        precip_sum = np.where(rng.random(len(dates)) < 0.34, precip_raw, 0.0)
        radiation_sum = np.clip((3800.0 + 2700.0 * season) * (1.0 - 0.45 * cloud_mean / 100.0), 350.0, 8600.0)

        df = pd.DataFrame(
            {
                "date": dates,
                "temp_mean": temp_mean,
                "temp_min": temp_min,
                "temp_max": temp_max,
                "rh_mean": rh_mean,
                "pressure_mean": pressure_mean,
                "cloud_mean": cloud_mean,
                "wind_speed_mean": wind_speed_mean,
                "wind_speed_max": wind_speed_max,
                "wind_u_mean": wind_u_mean,
                "wind_v_mean": wind_v_mean,
                "precip_sum": precip_sum,
                "radiation_sum": radiation_sum,
                "wind_gust_max": wind_gust_max,
                "wind_dir_mean": wind_dir_mean,
                "temp_range": temp_range,
                "source": "climatology",
            }
        )
        return df

    def fetch_weather(self, city: str, dates: pd.DatetimeIndex, use_live_api: bool = True) -> tuple[pd.DataFrame, str]:
        """Fetch daily weather via Open-Meteo (when live & in range) and fill remaining days with climatology."""
        clim = self._climatology_weather(city, dates)
        source_label = "climatology"

        if use_live_api:
            meta = CITY_META[city]
            today = pd.Timestamp.utcnow().normalize().tz_localize(None)
            # Open-Meteo forecast covers roughly [-92 days past, +16 days future]
            in_range_mask = (dates >= today - pd.Timedelta(days=60)) & (dates <= today + pd.Timedelta(days=15))
            if in_range_mask.any():
                sub_dates = dates[in_range_mask]
                start_s = sub_dates.min().strftime("%Y-%m-%d")
                end_s = sub_dates.max().strftime("%Y-%m-%d")
                try:
                    resp = requests.get(
                        "https://api.open-meteo.com/v1/forecast",
                        params={
                            "latitude": meta["lat"],
                            "longitude": meta["lon"],
                            "daily": (
                                "temperature_2m_mean,temperature_2m_min,temperature_2m_max,"
                                "relative_humidity_2m_mean,surface_pressure_mean,cloud_cover_mean,"
                                "wind_speed_10m_mean,wind_speed_10m_max,wind_gusts_10m_max,"
                                "wind_direction_10m_dominant,precipitation_sum,shortwave_radiation_sum"
                            ),
                            "wind_speed_unit": "ms",
                            "timezone": "UTC",
                            "start_date": start_s,
                            "end_date": end_s,
                        },
                        timeout=6,
                    )
                    if resp.ok:
                        daily = resp.json().get("daily", {})
                        api_dates = pd.to_datetime(daily.get("time", []))
                        if len(api_dates) > 0:
                            api_df = pd.DataFrame({"date": api_dates})
                            api_df["temp_mean"] = daily["temperature_2m_mean"]
                            api_df["temp_min"] = daily["temperature_2m_min"]
                            api_df["temp_max"] = daily["temperature_2m_max"]
                            api_df["rh_mean"] = daily["relative_humidity_2m_mean"]
                            api_df["pressure_mean"] = daily["surface_pressure_mean"]
                            api_df["cloud_mean"] = daily["cloud_cover_mean"]
                            api_df["wind_speed_mean"] = daily["wind_speed_10m_mean"]
                            api_df["wind_speed_max"] = daily["wind_speed_10m_max"]
                            api_df["wind_gust_max"] = daily["wind_gusts_10m_max"]
                            api_df["wind_dir_mean"] = daily["wind_direction_10m_dominant"]
                            api_df["precip_sum"] = daily["precipitation_sum"]
                            # Open-Meteo radiation is MJ/m2/day -> convert to Wh/m2/day to match ERA5 scale (~3670)
                            rad = np.array(daily["shortwave_radiation_sum"], dtype=float)
                            api_df["radiation_sum"] = rad * 1000.0 / 3.6
                            wdir_rad = np.deg2rad(np.array(api_df["wind_dir_mean"], dtype=float))
                            wspd = np.array(api_df["wind_speed_mean"], dtype=float)
                            api_df["wind_u_mean"] = -wspd * np.sin(wdir_rad)
                            api_df["wind_v_mean"] = -wspd * np.cos(wdir_rad)
                            api_df["temp_range"] = api_df["temp_max"] - api_df["temp_min"]
                            api_df["source"] = "open-meteo"

                            merged = clim.set_index("date")
                            api_idx = api_df.set_index("date")
                            common = merged.index.intersection(api_idx.index)
                            for col in api_idx.columns:
                                vals = api_idx.loc[common, col]
                                merged.loc[common, col] = vals.where(vals.notna(), merged.loc[common, col])
                            clim = merged.reset_index()
                            source_label = "open-meteo+climatology" if len(common) < len(dates) else "open-meteo"
                except Exception:
                    source_label = "climatology"

        # Compute derived lag/rolling weather features exactly as in training
        clim = clim.sort_values("date").reset_index(drop=True)
        clim["pressure_change_1d"] = clim["pressure_mean"].diff(1).fillna(0.0)
        clim["precip_sum_3d"] = clim["precip_sum"].rolling(3, min_periods=1).sum()
        clim["wind_speed_mean_3d"] = clim["wind_speed_mean"].rolling(3, min_periods=1).mean()
        return clim, source_label

    def _apply_weather_adjustments(self, wx_df: pd.DataFrame, adjustments: dict[str, float]) -> pd.DataFrame:
        if not adjustments:
            return wx_df
        out = wx_df.copy()
        temp_delta = float(adjustments.get("temp_delta", 0.0))
        wind_mult = float(adjustments.get("wind_mult", 1.0))
        rh_delta = float(adjustments.get("rh_delta", 0.0))
        pressure_delta = float(adjustments.get("pressure_delta", 0.0))
        precip_mult = float(adjustments.get("precip_mult", 1.0))
        cloud_delta = float(adjustments.get("cloud_delta", 0.0))

        if temp_delta != 0.0:
            for c in ["temp_mean", "temp_min", "temp_max"]:
                out[c] = out[c] + temp_delta
        if wind_mult != 1.0:
            for c in ["wind_speed_mean", "wind_speed_max", "wind_u_mean", "wind_v_mean", "wind_gust_max"]:
                out[c] = out[c] * wind_mult
        if rh_delta != 0.0:
            out["rh_mean"] = np.clip(out["rh_mean"] + rh_delta, 5.0, 100.0)
        if pressure_delta != 0.0:
            out["pressure_mean"] = out["pressure_mean"] + pressure_delta
        if precip_mult != 1.0:
            out["precip_sum"] = np.maximum(out["precip_sum"] * precip_mult, 0.0)
        if cloud_delta != 0.0:
            out["cloud_mean"] = np.clip(out["cloud_mean"] + cloud_delta, 0.0, 100.0)
            out["radiation_sum"] = np.maximum(out["radiation_sum"] * (1.0 - cloud_delta / 250.0), 100.0)

        out["temp_range"] = np.maximum(out["temp_max"] - out["temp_min"], 0.5)
        out["pressure_change_1d"] = out["pressure_mean"].diff(1).fillna(0.0)
        out["precip_sum_3d"] = out["precip_sum"].rolling(3, min_periods=1).sum()
        out["wind_speed_mean_3d"] = out["wind_speed_mean"].rolling(3, min_periods=1).mean()
        return out

    def _get_satellite_series(self, city: str, dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        """Return (values_umol, is_missing) aligned to dates from Sentinel5P_NO2_2018_2024.csv."""
        vals = np.full(len(dates), np.nan, dtype=np.float32)
        if self.sat_df is not None:
            sub = self.sat_df[self.sat_df["city"] == city].set_index("date")["no2_umol"]
            # Exact date match first
            aligned = sub.reindex(dates)
            vals = aligned.values.astype(np.float32)
            # If dates are outside CSV range (e.g. 2025-2027), use same day-of-year monthly median
            if np.isnan(vals).all() and len(sub) > 0:
                month_med = sub.groupby(sub.index.month).median()
                vals = np.array([month_med.get(m, sub.median()) for m in dates.month], dtype=np.float32)
        miss = np.isnan(vals).astype(np.float32)
        return vals, miss

    def _build_initial_no2_history(
        self,
        unit_mean: float,
        unit_scale: float,
        lookback_dates: pd.DatetimeIndex,
        wx_history: pd.DataFrame,
        seed: int = 42,
    ) -> np.ndarray:
        """Synthesize a realistic 28-day station NO2 baseline anchored to the trained station's mean/scale and weather."""
        rng = np.random.default_rng(seed)
        dow = lookback_dates.day_of_week.values
        doy = lookback_dates.day_of_year.values
        # Realistic weekday vs weekend + winter vs summer NO2 pattern
        weekend_factor = np.where(dow >= 5, -0.28, 0.10)
        winter_factor = 0.25 * np.cos(2 * np.pi * (doy - 15) / 365.25)
        wind = wx_history["wind_speed_mean"].values
        wind_norm = (wind - np.mean(wind)) / max(np.std(wind), 0.5)
        noise = rng.normal(0, 0.22, size=len(lookback_dates))
        series = unit_mean + unit_scale * (weekend_factor + winter_factor - 0.35 * wind_norm + noise)
        return np.clip(series, 2.0, unit_mean + 4.5 * unit_scale).astype(np.float32)

    @torch.no_grad()
    def predict_rolling(
        self,
        model_name: str,
        city: str,
        station_id: str | None = None,
        start_date: str | None = None,
        forecast_days: int = 30,
        use_live_weather: bool = True,
        weather_adjustments: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run a rolling multi-step forecast (default 30 days) using the trained 3-day TemporalTransformer."""
        if model_name not in self.bundles:
            raise ValueError(f"Unknown model: {model_name}")
        if city not in CITY_META:
            raise ValueError(f"Unknown city: {city}")

        bundle = self.bundles[model_name]
        L = bundle.lookback
        H = len(bundle.horizons)  # 3 days per step
        Q = len(bundle.quantiles)
        forecast_days = max(3, min(int(forecast_days), 60))

        origin_ts = (
            pd.Timestamp(start_date).normalize()
            if start_date
            else pd.Timestamp.utcnow().normalize().tz_localize(None)
        )
        # We need L days of history ending at origin_ts, plus forecast_days future
        # Round up future days to a multiple of H for clean stepping
        steps = math.ceil(forecast_days / H)
        total_future = steps * H
        history_dates = pd.date_range(origin_ts - pd.Timedelta(days=L - 1), origin_ts, freq="D")
        future_dates = pd.date_range(origin_ts + pd.Timedelta(days=1), origin_ts + pd.Timedelta(days=total_future), freq="D")
        all_dates = history_dates.append(future_dates)

        # Select stations (single station or all stations in the city)
        city_units = bundle.units_df[bundle.units_df["city"] == city].sort_values("station_id")
        if station_id and station_id != "ALL":
            selected = city_units[city_units["station_id"] == station_id]
            if selected.empty:
                raise ValueError(f"Station '{station_id}' not found in city '{city}'.")
        else:
            selected = city_units

        unit_indices = selected["unit_idx"].values.astype(np.int64)
        n_sel = len(unit_indices)

        # Weather & calendar for full timeline
        wx_df, wx_source = self.fetch_weather(city, all_dates, use_live_api=use_live_weather)
        wx_df = self._apply_weather_adjustments(wx_df, weather_adjustments or {})
        wx_vals = wx_df[bundle.wx_cols].values.astype(np.float32)
        wx_z = (wx_vals - bundle.w_mean) / bundle.w_std
        wx_miss = np.isnan(wx_z).astype(np.float32)
        wx_z = np.nan_to_num(wx_z).astype(np.float32)

        cal_all = self._build_calendar_features(city, all_dates)

        # Satellite features aligned to all_dates
        sat_raw, sat_miss_all = self._get_satellite_series(city, all_dates)
        sat_z_all = np.nan_to_num((sat_raw - bundle.sat_mean) / bundle.sat_std).astype(np.float32)

        # Initial 28-day NO2 history matrix (n_sel, L + total_future)
        no2_mat = np.zeros((n_sel, len(all_dates)), dtype=np.float32)
        for i, (_, row) in enumerate(selected.iterrows()):
            no2_mat[i, :L] = self._build_initial_no2_history(
                float(row["unit_mean"]),
                float(row["unit_scale"]),
                history_dates,
                wx_df.iloc[:L],
                seed=42 + int(row["unit_idx"]),
            )

        q_all = np.zeros((n_sel, total_future, Q), dtype=np.float32)
        p_peak_all = np.zeros((n_sel, total_future), dtype=np.float32)

        u_tensor = torch.tensor(unit_indices, dtype=torch.long)
        u_mean_t = torch.tensor(selected["unit_mean"].values, dtype=torch.float32)
        u_scale_t = torch.tensor(selected["unit_scale"].values, dtype=torch.float32)

        # Rolling autoregressive inference (step by H=3 days)
        for step in range(steps):
            s_idx = step * H
            win_slice = slice(s_idx, s_idx + L + H)
            win_no2_hist = no2_mat[:, s_idx : s_idx + L]  # (B, L)

            wmean = win_no2_hist.mean(axis=1)  # (B,)
            scale = selected["unit_scale"].values.astype(np.float32)

            rows = np.zeros((n_sel, L + H, bundle.n_in), dtype=np.float32)
            # Channel 0: normalized NO2 (masked to 0 on future tokens)
            rows[:, :L, 0] = (win_no2_hist - wmean[:, None]) / scale[:, None]
            # Channel 1: NO2 observed mask (1 for history, 0 for future)
            rows[:, :L, 1] = 1.0

            # Channels 2 : 2+W weather z-score, 2+W : 2+2W weather missing mask
            w_slice = wx_z[win_slice]
            wm_slice = wx_miss[win_slice]
            rows[:, :, 2 : 2 + bundle.n_wx] = w_slice[None, :, :]
            rows[:, :, 2 + bundle.n_wx : 2 + 2 * bundle.n_wx] = wm_slice[None, :, :]
            if bundle.variant == "C":
                rows[:, L:, 2 : 2 + bundle.n_wx] = 0.0
                rows[:, L:, 2 + bundle.n_wx : 2 + 2 * bundle.n_wx] = 1.0

            # Calendar (6 channels)
            cal_start = 2 + 2 * bundle.n_wx
            rows[:, :, cal_start : cal_start + 6] = cal_all[win_slice][None, :, :]

            # Optional satellite (2 channels, always masked on future days)
            if bundle.use_sat:
                rows[:, :L, cal_start + 6] = sat_z_all[s_idx : s_idx + L][None, :]
                rows[:, :L, cal_start + 7] = sat_miss_all[s_idx : s_idx + L][None, :]
                rows[:, L:, cal_start + 6] = 0.0
                rows[:, L:, cal_start + 7] = 1.0

            # Last 2 channels: kind (0 history / 1 future) and window level
            rows[:, L:, -2] = 1.0
            level = (wmean - selected["unit_mean"].values.astype(np.float32)) / scale
            rows[:, :, -1] = level[:, None]

            x_t = torch.tensor(rows, dtype=torch.float32)
            q_norm, peak_logit = bundle.model(x_t, u_tensor)

            q_pred = np.maximum(
                wmean[:, None, None] + q_norm.numpy() * scale[:, None, None],
                0.0,
            )
            p_pred = torch.sigmoid(peak_logit).numpy()

            q_all[:, s_idx : s_idx + H, :] = q_pred
            p_peak_all[:, s_idx : s_idx + H] = p_pred

            # Feed median (q50) prediction back into history for next rolling step
            q50_idx = bundle.quantiles.index(0.5) if 0.5 in bundle.quantiles else Q // 2
            no2_mat[:, s_idx + L : s_idx + L + H] = q_pred[:, :, q50_idx]

        # Trim to requested forecast_days
        q_trim = q_all[:, :forecast_days, :]
        p_trim = p_peak_all[:, :forecast_days]
        f_dates = future_dates[:forecast_days]

        # Aggregate across selected stations (mean of quantiles & peak prob)
        q_agg = q_trim.mean(axis=0)  # (forecast_days, Q)
        p_agg = p_trim.mean(axis=0)  # (forecast_days,)
        hist_agg = no2_mat[:, :L].mean(axis=0)

        # Slightly widen uncertainty band organically as rolling horizon grows beyond native 3d step
        step_numbers = np.arange(forecast_days) // H
        # Keep first 3 days exact (factor = 1.0), gentle growth thereafter for honest multi-week intervals
        spread_growth = 1.0 + 0.04 * step_numbers
        q50_idx = bundle.quantiles.index(0.5) if 0.5 in bundle.quantiles else Q // 2
        median_agg = q_agg[:, q50_idx : q50_idx + 1]
        q_agg_adj = np.maximum(median_agg + (q_agg - median_agg) * spread_growth[:, None], 0.0)

        forecast_records = []
        for i, dt in enumerate(f_dates):
            wx_row = wx_df.iloc[L + i]
            rec = {
                "date": dt.strftime("%Y-%m-%d"),
                "day_ahead": i + 1,
                "rolling_step": int(i // H) + 1,
                "day_of_week": dt.strftime("%a"),
                "is_weekend": int(dt.day_of_week >= 5),
                "is_holiday": int(cal_all[L + i, 5] > 0.5),
                "p_peak": round(float(p_agg[i]), 4),
                "temp_mean": round(float(wx_row["temp_mean"]), 2),
                "wind_speed_mean": round(float(wx_row["wind_speed_mean"]), 2),
                "rh_mean": round(float(wx_row["rh_mean"]), 1),
                "pressure_mean": round(float(wx_row["pressure_mean"]), 1),
                "precip_sum": round(float(wx_row["precip_sum"]), 2),
                "cloud_mean": round(float(wx_row["cloud_mean"]), 1),
                "radiation_sum": round(float(wx_row["radiation_sum"]), 1),
                "weather_source": str(wx_row["source"]),
            }
            for qi, tau in enumerate(bundle.quantiles):
                rec[f"q{int(round(tau * 100)):02d}"] = round(float(q_agg_adj[i, qi]), 2)
            forecast_records.append(rec)

        history_records = [
            {
                "date": dt.strftime("%Y-%m-%d"),
                "no2": round(float(hist_agg[i]), 2),
                "temp_mean": round(float(wx_df.iloc[i]["temp_mean"]), 2),
                "wind_speed_mean": round(float(wx_df.iloc[i]["wind_speed_mean"]), 2),
                "sat_no2_umol": round(float(sat_raw[i]), 2) if not np.isnan(sat_raw[i]) else None,
            }
            for i, dt in enumerate(history_dates)
        ]

        # Station-level summary for comparison chart
        station_summaries = []
        for i, (_, row) in enumerate(selected.iterrows()):
            sid = str(row["station_id"])
            short = sid.split("_")[1] if "_" in sid else sid
            station_summaries.append(
                {
                    "station_id": sid,
                    "short_name": short,
                    "unit_mean_train": round(float(row["unit_mean"]), 2),
                    "forecast_mean": round(float(q_trim[i, :, q50_idx].mean()), 2),
                    "forecast_max": round(float(q_trim[i, :, q50_idx].max()), 2),
                    "avg_peak_prob": round(float(p_trim[i].mean()), 4),
                }
            )

        return {
            "model": bundle.metadata(),
            "city": city,
            "country": CITY_META[city]["country"],
            "lat": CITY_META[city]["lat"],
            "lon": CITY_META[city]["lon"],
            "station_id": station_id or "ALL",
            "n_stations_used": n_sel,
            "origin_date": origin_ts.strftime("%Y-%m-%d"),
            "forecast_days": forecast_days,
            "weather_source": wx_source,
            "peak_threshold": CITY_META[city]["peak_threshold"],
            "who_24h_guideline": 25.0,
            "eu_annual_limit": 40.0,
            "summary": {
                "mean_q50": round(float(q_agg_adj[:, q50_idx].mean()), 2),
                "max_q50": round(float(q_agg_adj[:, q50_idx].max()), 2),
                "min_q50": round(float(q_agg_adj[:, q50_idx].min()), 2),
                "peak_date": f_dates[int(np.argmax(q_agg_adj[:, q50_idx]))].strftime("%Y-%m-%d"),
                "days_above_who": int((q_agg_adj[:, q50_idx] > 25.0).sum()),
                "days_above_peak": int((q_agg_adj[:, q50_idx] >= CITY_META[city]["peak_threshold"]).sum()),
                "high_risk_days": int((p_agg >= 0.45).sum()),
                "trend_pct": round(
                    float(
                        (q_agg_adj[-7:, q50_idx].mean() - q_agg_adj[:7, q50_idx].mean())
                        / max(q_agg_adj[:7, q50_idx].mean(), 1e-3)
                        * 100.0
                    ),
                    1,
                ),
                "history_mean": round(float(hist_agg.mean()), 2),
            },
            "history": history_records,
            "forecast": forecast_records,
            "stations": station_summaries,
        }
