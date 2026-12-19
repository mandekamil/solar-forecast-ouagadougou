"""
Prévision de l'irradiation solaire journalière à Ouagadougou par machine learning.

Données : NASA POWER (gratuit, sans clé API), 2015-2025.
Question : peut-on prévoir l'irradiation solaire de DEMAIN à partir de la météo
           d'aujourd'hui et des jours précédents ? Et de combien un modèle de
           machine learning fait-il mieux que des méthodes simples ?

Usage :
    python solar_forecast.py              # télécharge les vraies données NASA
    python solar_forecast.py --synthetic  # données fictives, pour tester le code hors-ligne
"""
import argparse
import json
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAT, LON = 12.3714, -1.5197          # Ouagadougou
DATA_DIR, OUT_DIR = Path("data"), Path("results")
API = "https://power.larc.nasa.gov/api/temporal/daily/point"
TARGET = "GHI"                        # irradiation globale horizontale, kWh/m²/jour
PV_KWP, PV_PR = 5.0, 0.75             # hypothèses : installation de 5 kWc, performance ratio 0,75


# ----------------------------------------------------------------------------
# 1. DONNÉES
# ----------------------------------------------------------------------------
def _fetch(params, community, year):
    url = (f"{API}?parameters={','.join(params)}&community={community}"
           f"&longitude={LON}&latitude={LAT}&start={year}0101&end={year}1231&format=JSON")
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.load(r)["properties"]["parameter"]
    return pd.DataFrame(data)


def download_nasa(start_year, end_year):
    """Télécharge année par année. L'irradiation est demandée en communauté RE
    (unité kWh/m²/jour), la météo en communauté AG."""
    frames = []
    for y in range(start_year, end_year + 1):
        print(f"  téléchargement {y}...")
        ghi = _fetch(["ALLSKY_SFC_SW_DWN"], "RE", y).rename(columns={"ALLSKY_SFC_SW_DWN": "GHI"})
        met = _fetch(["T2M", "RH2M", "WS2M", "PRECTOTCORR"], "AG", y)
        met = met.rename(columns={"T2M": "TEMP", "RH2M": "HUMID", "WS2M": "VENT", "PRECTOTCORR": "PLUIE"})
        frames.append(ghi.join(met))
    df = pd.concat(frames)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.sort_index()


def synthetic_data(start_year, end_year, seed=0):
    """Données FICTIVES (saisonnalité + saison des pluies + bruit). Sert uniquement
    à vérifier que le pipeline tourne. Ne JAMAIS présenter ses résultats comme réels."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    doy = idx.dayofyear.values
    base = 5.8 - 1.0 * np.exp(-((doy - 220) / 45.0) ** 2) + 0.3 * np.cos(2 * np.pi * (doy - 80) / 365)
    cloud = np.zeros(len(idx))
    for i in range(1, len(idx)):                       # nébulosité persistante
        cloud[i] = 0.6 * cloud[i - 1] + rng.normal(0, 0.55)
    wet = np.exp(-((doy - 220) / 60.0) ** 2)
    ghi = np.clip(base - 0.8 * wet * np.abs(cloud) - 0.2 * cloud + rng.normal(0, 0.15, len(idx)), 1.0, 7.8)
    return pd.DataFrame({
        "GHI": ghi,
        "TEMP": 28 + 5 * np.cos(2 * np.pi * (doy - 110) / 365) - 1.2 * wet + 0.5 * (ghi - 5) + rng.normal(0, 0.8, len(idx)),
        "HUMID": np.clip(35 + 40 * wet + 8 * np.abs(cloud) + rng.normal(0, 4, len(idx)), 8, 98),
        "VENT": np.clip(2.5 + rng.normal(0, 0.6, len(idx)), 0.3, 8),
        "PLUIE": np.clip(wet * np.abs(cloud) * 6 * rng.random(len(idx)) - 0.5, 0, None),
    }, index=idx)


def load_data(args):
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / ("synthetic.csv" if args.synthetic else "ouagadougou_nasa_power.csv")
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    df = synthetic_data(args.start_year, args.end_year) if args.synthetic else download_nasa(args.start_year, args.end_year)
    df.to_csv(cache)
    return df


# ----------------------------------------------------------------------------
# 2. NETTOYAGE ET VARIABLES
# ----------------------------------------------------------------------------
def clean(df):
    df = df.replace(-999, np.nan)                     # -999 = valeur manquante dans NASA POWER
    print(f"Valeurs manquantes avant nettoyage : {int(df.isna().sum().sum())}")
    df = df.interpolate(limit=3).dropna()
    return df


def make_features(df):
    """Chaque ligne = un jour t. On prédit GHI(t+1) avec ce qu'on sait au jour t."""
    X = pd.DataFrame(index=df.index)
    for lag in (0, 1, 2, 6):                          # GHI aujourd'hui, hier, avant-hier, il y a une semaine
        X[f"GHI_j-{lag}"] = df["GHI"].shift(lag)
    X["GHI_moy7"] = df["GHI"].rolling(7).mean()
    X["GHI_moy30"] = df["GHI"].rolling(30).mean()
    for c in ("TEMP", "HUMID", "VENT", "PLUIE"):
        X[f"{c}_j"] = df[c]
    X["PLUIE_cumul7"] = df["PLUIE"].rolling(7).sum()
    X["HUMID_var1"] = df["HUMID"].diff()              # l'humidité monte-t-elle ? (signal de nuages / mousson)
    nxt = df.index + pd.Timedelta(days=1)             # saison du jour à prévoir
    X["saison_sin"] = np.sin(2 * np.pi * nxt.dayofyear / 365.25)
    X["saison_cos"] = np.cos(2 * np.pi * nxt.dayofyear / 365.25)
    y = df["GHI"].shift(-1)
    data = X.join(y.rename("y")).dropna()
    return data.drop(columns="y"), data["y"]


# ----------------------------------------------------------------------------
# 3. MODÈLES ET ÉVALUATION
# ----------------------------------------------------------------------------
def scores(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred)}


def climatology_baseline(y_train, idx_test):
    """Prévision 'naïve intelligente' : moyenne historique du même jour de l'année (±7 jours)."""
    doy_train = (y_train.index + pd.Timedelta(days=1)).dayofyear.values
    out = []
    for d in (idx_test + pd.Timedelta(days=1)).dayofyear:
        diff = np.abs(doy_train - d)
        diff = np.minimum(diff, 365 - diff)
        out.append(y_train.values[diff <= 7].mean())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="données fictives (test du code uniquement)")
    ap.add_argument("--start-year", type=int, default=2015)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--test-years", type=int, default=3, help="nombre d'années finales réservées au test")
    args = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    print("1) Chargement des données")
    df = clean(load_data(args))
    print(f"   {len(df)} jours, de {df.index[0].date()} à {df.index[-1].date()}")
    X, y = make_features(df)

    # Découpage CHRONOLOGIQUE : on entraîne sur le passé, on teste sur le futur.
    # (un découpage aléatoire mélangerait passé et futur et gonflerait artificiellement les scores)
    cut = X.index.max() - pd.DateOffset(years=args.test_years)
    Xtr, ytr, Xte, yte = X[X.index <= cut], y[y.index <= cut], X[X.index > cut], y[y.index > cut]
    print(f"2) Entraînement : {len(Xtr)} jours | Test : {len(Xte)} jours (après {cut.date()})")

    preds = {
        "Persistance (demain = aujourd'hui)": Xte["GHI_j-0"].values,
        "Climatologie (moyenne du jour)": climatology_baseline(ytr, Xte.index),
    }
    models = {
        "Régression Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
    }
    fitted = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        preds[name] = m.predict(Xte)
        fitted[name] = m

    print("3) Résultats sur la période de test (GHI en kWh/m²/jour)")
    res = pd.DataFrame({k: scores(yte, v) for k, v in preds.items()}).T
    ref = res.loc["Persistance (demain = aujourd'hui)", "MAE"]
    res["Gain MAE vs persistance (%)"] = 100 * (ref - res["MAE"]) / ref
    print(res.round(3).to_string())
    res.round(4).to_csv(OUT_DIR / "metrics.csv")

    # --- Graphiques ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    res["MAE"].sort_values(ascending=False).plot.barh(ax=ax, color="#1B2266")
    ax.set_xlabel("Erreur absolue moyenne (kWh/m²/jour) - plus bas = mieux")
    ax.set_title("Prévision de l'irradiation de demain, Ouagadougou")
    fig.tight_layout(); fig.savefig(OUT_DIR / "comparaison_modeles.png", dpi=150); plt.close(fig)

    best = res.drop(index=["Persistance (demain = aujourd'hui)", "Climatologie (moyenne du jour)"])["MAE"].idxmin()
    fig, ax = plt.subplots(figsize=(10, 4))
    last = yte.index[-120:]
    ax.plot(last, yte.loc[last], label="Réel", color="#1B2266")
    ax.plot(last, pd.Series(preds[best], index=yte.index).loc[last], label=f"Prévu ({best})", color="#F5A31A")
    ax.set_ylabel("GHI (kWh/m²/jour)"); ax.legend(); ax.set_title("120 derniers jours de la période de test")
    fig.tight_layout(); fig.savefig(OUT_DIR / "prevu_vs_reel.png", dpi=150); plt.close(fig)

    rf = fitted["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=Xtr.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="#F5A31A"); ax.set_title("Variables les plus utiles (Random Forest)")
    fig.tight_layout(); fig.savefig(OUT_DIR / "importance_variables.png", dpi=150); plt.close(fig)

    # --- Traduction en énergie PV (estimation simplifiée) -------------------
    # E (kWh/jour) = GHI (kWh/m²/jour) x Pcrête (kWc) x PR   (le GHI en kWh/m²/jour = heures de plein soleil)
    e_real = yte * PV_KWP * PV_PR
    e_pred = pd.Series(preds[best], index=yte.index) * PV_KWP * PV_PR
    mae_e = mean_absolute_error(e_real, e_pred)
    print(f"\n4) Installation PV fictive de {PV_KWP:g} kWc (PR = {PV_PR}) : "
          f"production moyenne {e_real.mean():.1f} kWh/jour, "
          f"erreur de prévision du meilleur modèle ({best}) = {mae_e:.2f} kWh/jour "
          f"({100 * mae_e / e_real.mean():.1f} %)")
    print(f"\nGraphiques et metrics.csv enregistrés dans {OUT_DIR}/")
    if args.synthetic:
        print("\n/!\\ DONNÉES FICTIVES : ces résultats ne valent rien scientifiquement. Relancez sans --synthetic.")


if __name__ == "__main__":
    main()
