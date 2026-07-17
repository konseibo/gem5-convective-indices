"""
calc_indices_ucd_mpi.py
Calcul des indices de convection MetPy depuis fichiers RPN horaires ucd (2.5 km).

Architecture MPI identique à calc_cape_ucd_mpi.py :
  - Rank 0 lit le fichier RPN un niveau à la fois, Scatterv aux workers
  - Chaque worker calcule tous les indices sur sa tranche de colonnes
  - Gatherv collecte sur rank 0, écriture streaming netCDF4

Indices calculés (un seul fichier de sortie) :
  Thermodynamiques :
    CAPE_SB, CIN_SB   surface_based_cape_cin
    CAPE_MU, CIN_MU   most_unstable_cape_cin
    CAPE_ML, CIN_ML   mixed_layer_cape_cin (depth=100 hPa)
    DCAPE             downdraft_cape
    LI                lifted_index
    SI                showalter_index
    KI                k_index
    TT                total_totals_index
    VT                vertical_totals
    CT                cross_totals
    SWEAT             sweat_index (nécessite U, V à 850 hPa)
    PW                precipitable_water
    GDI               galvez_davison_index
  Précipitations :
    PC                PR - AE [kg/m²]
    CAPExPC           CAPE_SB × PC

Niveaux isobares interpolés depuis hybrides : 500, 700, 850, 925, 1000 hPa

Usage :
  srun python calc_indices_ucd_mpi.py \\
    --dm_list fichier1 fichier2 ... \\
    --pm_list fichier1 fichier2 ... \\
    --out /path/INDICES_ucd_EDT20230601.nc --member ucd
"""

import argparse
import logging
import warnings
import sys
import re
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

import metpy.calc as mpcalc
from metpy.units import units as munits
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

logging.basicConfig(
    level=logging.INFO if RANK == 0 else logging.WARNING,
    format=f"%(asctime)s [rank {RANK:04d}] [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# Niveaux isobares cibles pour l'interpolation [hPa] — décroissant
ISOBAR_LEVELS = np.array([1000., 925., 850., 700., 500., 400., 300., 200.],
                          dtype=np.float32)

# Noms des indices de sortie et leur fill_value
THERMO_VARS = [
    # ── CAPE/CIN ───────────────────────────────────────────────────────────────
    ("CAPE",    "Surface-Based CAPE (alias CAPE_SB)",           "J kg-1",       0.),
    ("CIN",     "Surface-Based CIN (alias CIN_SB)",             "J kg-1",       0.),
    ("CAPE_SB", "Surface-Based CAPE",                           "J kg-1",       0.),
    ("CIN_SB",  "Surface-Based CIN",                            "J kg-1",       0.),
    ("CAPE_MU", "Most-Unstable CAPE",                           "J kg-1",       0.),
    ("CIN_MU",  "Most-Unstable CIN",                            "J kg-1",       0.),
    ("CAPE_ML", "Mixed-Layer CAPE (depth=100 hPa)",             "J kg-1",       0.),
    ("CIN_ML",  "Mixed-Layer CIN (depth=100 hPa)",              "J kg-1",       0.),
    ("DCAPE",   "Downdraft CAPE",                               "J kg-1",       0.),
    # ── Indices thermodynamiques ───────────────────────────────────────────────
    ("LI",      "Lifted Index",                                 "K",        -9999.),
    ("SI",      "Showalter Index",                              "K",        -9999.),
    ("KI",      "K Index",                                      "K",        -9999.),
    ("TT",      "Total Totals Index",                           "K",        -9999.),
    ("VT",      "Vertical Totals",                              "K",        -9999.),
    ("CT",      "Cross Totals",                                 "K",        -9999.),
    ("SWEAT",   "SWEAT Index",                                  "1",        -9999.),
    ("PW",      "Precipitable Water",                           "kg m-2",   -9999.),
    ("GDI",     "Galvez-Davison Index",                         "1",        -9999.),
    # ── Précipitations ─────────────────────────────────────────────────────────
    ("PC",         "Précipitations convectives estimées (PR-AE)", "kg m-2",    0.),
    # ── Produits CAPE × PC (PC = PR - AE) ─────────────────────────────────────
    ("CAPExPC",    "CAPE_SB × PC",                              "J kg-1 kg m-2", 0.),
    ("CAPE_SBxPC", "CAPE_SB × PC",                              "J kg-1 kg m-2", 0.),
    ("CAPE_MUxPC", "CAPE_MU × PC",                              "J kg-1 kg m-2", 0.),
    ("CAPE_MLxPC", "CAPE_ML × PC",                              "J kg-1 kg m-2", 0.),
    # ── Produits CAPE × PR (précipitation totale) ──────────────────────────────
    ("CAPExPR",    "CAPE_SB × PR",                              "J kg-1 m s-1",  0.),
    ("CAPE_SBxPR", "CAPE_SB × PR",                              "J kg-1 m s-1",  0.),
    ("CAPE_MUxPR", "CAPE_MU × PR",                              "J kg-1 m s-1",  0.),
    ("CAPE_MLxPR", "CAPE_ML × PR",                              "J kg-1 m s-1",  0.),
]


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────────────────────────────────────

def find_hourly_files(directory: Path, prefix: str, date: str) -> list:
    files = sorted(
        directory.glob(f"{prefix}*_{date}.??h"),
        key=lambda f: int(m.group(1))
                      if (m := re.search(r'\.(\d{2})h$', f.name)) else 99)
    if RANK == 0:
        log.info("Fichiers %s pour %s : %d", prefix, date, len(files))
    return files


def get_hour(path: Path) -> int:
    m = re.search(r'\.(\d{2})h$', path.name)
    return int(m.group(1)) if m else -1


def get_counts_offsets(N: int):
    base    = N // SIZE
    extras  = N % SIZE
    counts  = np.array([base + (1 if r < extras else 0)
                        for r in range(SIZE)], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts[:-1])]).astype(np.int32)
    return counts, offsets


# ─────────────────────────────────────────────────────────────────────────────
# Calcul des indices sur une tranche de colonnes
# ─────────────────────────────────────────────────────────────────────────────

def compute_indices_slice(TT_sl, TD_sl, P_sl, U_sl, V_sl):
    """
    Calcule tous les indices de convection MetPy sur une tranche de colonnes.

    TT_sl, TD_sl, P_sl : (nlev, ncols) float32 — niveaux hybrides, p décroissant
    U_sl, V_sl         : (nlev_uv, ncols) float32 — niveaux hybrides (level3)

    Retourne un dict {nom: array(ncols,) float32}
    """
    nlev, ncols = TT_sl.shape

    # Initialiser les sorties à NaN
    out = {name: np.full(ncols, fv, dtype=np.float32)
           for name, _, _, fv in THERMO_VARS
           if name not in ("PC", "CAPExPC")}

    for col in range(ncols):
        try:
            p_col  = P_sl[:, col]
            tt_col = TT_sl[:, col]
            td_col = TD_sl[:, col]

            # Inverser la coordonnée verticale : niveaux hybrides haut→bas
            # (niveau 0 = sommet ~25 hPa, niveau -1 = surface ~P0)
            # [::-1] donne surface en premier pour MetPy
            # Pas de filtre sentinelle : dans ucd tous les 67 niveaux sont valides
            p_v  = p_col[::-1]
            tt_v = tt_col[::-1]
            td_v = td_col[::-1]

            p_u   = p_v  * munits.hPa
            tt_u  = tt_v * munits.kelvin
            td_u  = td_v * munits.kelvin

            # ── CAPE/CIN ───────────────────────────────────────────
            # Surface-Based
            parc_sb = mpcalc.parcel_profile(p_u, tt_u[0], td_u[0])
            cape_sb, cin_sb = mpcalc.cape_cin(p_u, tt_u, td_u, parc_sb)
            out["CAPE_SB"][col] = max(float(cape_sb.magnitude), 0.)
            out["CIN_SB"][col]  = min(float(cin_sb.magnitude),  0.)

            # Most-Unstable
            try:
                cape_mu, cin_mu = mpcalc.most_unstable_cape_cin(p_u, tt_u, td_u)
                out["CAPE_MU"][col] = max(float(cape_mu.magnitude), 0.)
                out["CIN_MU"][col]  = min(float(cin_mu.magnitude),  0.)
            except Exception:
                pass

            # Mixed-Layer (depth=100 hPa)
            try:
                cape_ml, cin_ml = mpcalc.mixed_layer_cape_cin(
                    p_u, tt_u, td_u, depth=100*munits.hPa)
                out["CAPE_ML"][col] = max(float(cape_ml.magnitude), 0.)
                out["CIN_ML"][col]  = min(float(cin_ml.magnitude),  0.)
            except Exception:
                pass

            # Downdraft CAPE — retourne (dcape, pressure_profile, temp_profile)
            try:
                dcape_result = mpcalc.downdraft_cape(p_u, tt_u, td_u)
                dcape_val    = dcape_result[0]   # premier élément = DCAPE scalaire
                out["DCAPE"][col] = max(float(dcape_val.to("J/kg").magnitude), 0.)
            except Exception:
                pass

            # ── Interpolation isobarique ───────────────────────────
            # Niveaux disponibles dans le profil, p décroissant
            p_np = p_v.astype(np.float64)

            def interp_to_iso(values, iso_hpa):
                """Interpole log-linéaire vers un niveau isobarique."""
                if iso_hpa > p_np[0] or iso_hpa < p_np[-1]:
                    return np.nan
                return float(np.interp(np.log(iso_hpa),
                                       np.log(p_np[::-1]),
                                       values[::-1].astype(np.float64)))

            tt_500  = interp_to_iso(tt_v, 500.)
            tt_700  = interp_to_iso(tt_v, 700.)
            tt_850  = interp_to_iso(tt_v, 850.)
            tt_925  = interp_to_iso(tt_v, 925.)
            td_500  = interp_to_iso(td_v, 500.)
            td_700  = interp_to_iso(td_v, 700.)
            td_850  = interp_to_iso(td_v, 850.)
            td_925  = interp_to_iso(td_v, 925.)

            # ── Indices nécessitant des niveaux isobares ───────────
            # Lifted Index
            try:
                li = mpcalc.lifted_index(p_u, tt_u, parc_sb)
                out["LI"][col] = float(li.magnitude)
            except Exception:
                pass

            # Showalter Index (besoin 850 et 500 hPa)
            if not (np.isnan(tt_850) or np.isnan(td_850) or np.isnan(tt_500)):
                try:
                    p_si  = np.array([850., 500.]) * munits.hPa
                    tt_si = np.array([tt_850, tt_500]) * munits.kelvin
                    td_si = np.array([td_850, td_500]) * munits.kelvin
                    si = mpcalc.showalter_index(p_si, tt_si, td_si)
                    out["SI"][col] = float(si.magnitude)
                except Exception:
                    pass

            # K Index (besoin 850, 700, 500 hPa)
            if not any(np.isnan(x) for x in [tt_850,tt_700,tt_500,td_850,td_700]):
                try:
                    p_ki  = np.array([850., 700., 500.]) * munits.hPa
                    tt_ki = np.array([tt_850, tt_700, tt_500]) * munits.kelvin
                    td_ki = np.array([td_850, td_700, td_500]) * munits.kelvin
                    ki = mpcalc.k_index(p_ki, tt_ki, td_ki)
                    out["KI"][col] = float(ki.magnitude)
                except Exception:
                    pass

            # Total Totals, Vertical Totals, Cross Totals (850 et 500 hPa)
            if not any(np.isnan(x) for x in [tt_850,tt_500,td_850,td_500]):
                try:
                    p_tt  = np.array([850., 500.]) * munits.hPa
                    tt_tt = np.array([tt_850, tt_500]) * munits.kelvin
                    td_tt = np.array([td_850, td_500]) * munits.kelvin
                    tt_idx = mpcalc.total_totals_index(p_tt, tt_tt, td_tt)
                    out["TT"][col] = float(tt_idx.magnitude)
                    vt = mpcalc.vertical_totals(p_tt, tt_tt)
                    out["VT"][col] = float(vt.magnitude)
                    ct = mpcalc.cross_totals(p_tt, tt_tt, td_tt)
                    out["CT"][col] = float(ct.magnitude)
                except Exception:
                    pass

            # SWEAT Index (850 et 500 hPa, avec vent)
            if (U_sl is not None and V_sl is not None
                    and not any(np.isnan(x) for x in [tt_850,td_850,tt_500,td_500])):
                try:
                    # Vent interpolé à 850 hPa (niveaux hybrides de level3)
                    p_uv   = P_sl[:V_sl.shape[0], col]
                    valid_uv = p_uv > 0
                    p_uv_v = p_uv[valid_uv]
                    u_v    = U_sl[:, col][valid_uv]
                    v_v    = V_sl[:, col][valid_uv]
                    # Inverser coordonnée verticale (haut→bas → surface en premier)
                    p_uv_v = p_uv_v[::-1]
                    u_v    = u_v[::-1]
                    v_v    = v_v[::-1]

                    u_850 = interp_to_iso(u_v, 850.) if len(p_uv_v) > 2 else np.nan
                    v_850 = interp_to_iso(v_v, 850.) if len(p_uv_v) > 2 else np.nan
                    u_500 = interp_to_iso(u_v, 500.) if len(p_uv_v) > 2 else np.nan
                    v_500 = interp_to_iso(v_v, 500.) if len(p_uv_v) > 2 else np.nan

                    if not any(np.isnan(x) for x in [u_850,v_850,u_500,v_500]):
                        sp_850 = float(mpcalc.wind_speed(
                            u_850*munits('m/s'), v_850*munits('m/s')).magnitude)
                        dir_850 = float(mpcalc.wind_direction(
                            u_850*munits('m/s'), v_850*munits('m/s')).to('degree').magnitude)
                        sp_500 = float(mpcalc.wind_speed(
                            u_500*munits('m/s'), v_500*munits('m/s')).magnitude)
                        dir_500 = float(mpcalc.wind_direction(
                            u_500*munits('m/s'), v_500*munits('m/s')).to('degree').magnitude)

                        p_sw  = np.array([850., 500.]) * munits.hPa
                        tt_sw = np.array([tt_850, tt_500]) * munits.kelvin
                        td_sw = np.array([td_850, td_500]) * munits.kelvin
                        sp_sw = np.array([sp_850, sp_500]) * munits('m/s')
                        di_sw = np.array([dir_850, dir_500]) * munits.degree
                        sw = mpcalc.sweat_index(p_sw, tt_sw, td_sw, sp_sw, di_sw)
                        out["SWEAT"][col] = float(sw.magnitude)
                except Exception:
                    pass

            # Precipitable Water — MetPy retourne en mm, 1 mm = 1 kg/m²
            try:
                pw = mpcalc.precipitable_water(p_u, td_u)
                out["PW"][col] = float(pw.to("mm").magnitude)   # mm = kg/m²
            except Exception:
                pass

            # Galvez-Davison Index
            # mixing_ratio(e, p) où e = esat(Td) = vapeur d'eau actuelle
            try:
                e_act = mpcalc.saturation_vapor_pressure(td_u)  # esat(Td) [Pa]
                mr_v  = mpcalc.mixing_ratio(e_act, p_u)         # w [kg/kg]
                p_sfc = p_u[0]
                gdi   = mpcalc.galvez_davison_index(p_u, tt_u, mr_v, p_sfc)
                out["GDI"][col] = float(gdi.magnitude)
            except Exception:
                pass

        except Exception:
            pass

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Lecture des métadonnées — rank 0 seulement
# ─────────────────────────────────────────────────────────────────────────────

def _read_metadata(dm_path: Path) -> dict:
    import xarray as xr
    ds   = xr.open_dataset(str(dm_path), engine="fstd")

    lev2 = next(d for d in ds["TT"].dims
                if d not in ("time","rlat","rlon","x","y","height"))
    suf2 = lev2.replace("level", "")

    lev3 = next(d for d in ds["U"].dims
                if d not in ("time","rlat","rlon","x","y","height"))
    suf3 = lev3.replace("level", "")

    lat_n = next((v for v in ds.coords if v.lower() in ("lat","latitude")), None)
    lon_n = next((v for v in ds.coords if v.lower() in ("lon","longitude")), None)
    lat   = ds[lat_n].values.astype(np.float32) if lat_n else None
    lon   = ds[lon_n].values.astype(np.float32) if lon_n else None
    if lon is not None:
        lon = np.where(lon > 180., lon - 360., lon)

    nrlat = int(ds.sizes.get("rlat", ds.sizes.get("y", 0)))
    nrlon = int(ds.sizes.get("rlon", ds.sizes.get("x", 0)))

    meta = {
        "a2":    ds[f"a_{suf2}"].values.astype(np.float64),
        "b2":    ds[f"b_{suf2}"].values.astype(np.float64),
        "a3":    ds[f"a_{suf3}"].values.astype(np.float64),
        "b3":    ds[f"b_{suf3}"].values.astype(np.float64),
        "pref":  float(ds["pref"].values),
        "lev2":  lev2,
        "lev3":  lev3,
        "nlev2": int(ds.sizes[lev2]),
        "nlev3": int(ds.sizes[lev3]),
        "nrlat": nrlat,
        "nrlon": nrlon,
        "time":  ds["time"].values[0],
        "lat":   lat,
        "lon":   lon,
    }
    ds.close()
    return meta


def _read_pc(pm_path: Path, nrlat: int, nrlon: int) -> np.ndarray:
    import xarray as xr
    try:
        ds = xr.open_dataset(str(pm_path), engine="fstd")
        def _g2d(v):
            if v not in ds:
                return np.zeros((nrlat, nrlon), dtype=np.float32)
            a = ds[v].isel(time=0).values.astype(np.float32)
            while a.ndim > 2: a = a[0]
            return a
        PR = _g2d("PR"); AE = _g2d("AE")
        pc = np.maximum((PR - AE) * 3600.0 * 1000.0, 0.).astype(np.float32)
        ds.close()
        return pc
    except Exception:
        return np.zeros((nrlat, nrlon), dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Traitement d'un fichier horaire — lecture niveau par niveau
# ─────────────────────────────────────────────────────────────────────────────

def process_one_hour(dm_path: Path, pm_path, meta: dict):
    """
    Architecture Send/Recv point-à-point — évite les timeouts PMIx collectifs.

    Rank 0 lit tout le fichier, prépare le profil complet de chaque worker
    (nlev2+nlev3 niveaux × 5 variables) en un seul tableau, et l'envoie
    via Send. Chaque worker calcule à son propre rythme puis renvoie ses
    résultats via Send. Rank 0 reçoit dans l'ordre avec Recv.
    Aucun barrier collectif → pas de timeout PMIx.
    """
    import xarray as xr

    nrlat  = meta["nrlat"]; nrlon = meta["nrlon"]
    nlev2  = meta["nlev2"]; nlev3 = meta["nlev3"]
    a2     = meta["a2"];    b2    = meta["b2"]
    a3     = meta["a3"];    b3    = meta["b3"]
    pref   = meta["pref"]
    N      = nrlat * nrlon

    counts, offsets = get_counts_offsets(N)
    my_ncols = int(counts[RANK])

    # Nombre de variables computées (hors PC et produits)
    VARS_COMPUTE = [name for name, _, _, _ in THERMO_VARS
                    if name not in ("PC", "CAPExPC", "CAPE_SBxPC", "CAPE_MUxPC",
                                    "CAPE_MLxPC", "CAPExPR", "CAPE_SBxPR",
                                    "CAPE_MUxPR", "CAPE_MLxPR")]
    n_vars = len(VARS_COMPUTE)

    # ── Rank 0 : lire et envoyer ──────────────────────────────────────
    if RANK == 0:
        ds    = xr.open_dataset(str(dm_path), engine="fstd")
        lev2  = meta["lev2"]; lev3 = meta["lev3"]
        ps_fl = ds["P0"].isel(time=0).values.astype(np.float32).ravel()
        lr    = np.log(ps_fl / pref)

        # Lire tous les niveaux en mémoire une seule fois
        TT_all = (ds["TT"].isel(time=0).values.astype(np.float32) + 273.15
                  ).reshape(nlev2, N)
        TD_all = (ds["TD"].isel(time=0).values.astype(np.float32) + 273.15
                  ).reshape(nlev2, N)
        U_all  = ds["U"].isel(time=0).values.astype(np.float32).reshape(nlev3, N)
        V_all  = ds["V"].isel(time=0).values.astype(np.float32).reshape(nlev3, N)
        ds.close()

        # Calculer la pression pour tous les niveaux
        P2_all = np.zeros((nlev2, N), dtype=np.float32)
        P3_all = np.zeros((nlev3, N), dtype=np.float32)
        for k in range(nlev2):
            P2_all[k] = np.exp(a2[k] + b2[k] * lr) / 100.
        for k in range(nlev3):
            P3_all[k] = np.exp(a3[k] + b3[k] * lr) / 100.

        # Envoyer à chaque worker : un seul tableau (5*nlev, ncols)
        for dest in range(1, SIZE):
            s = int(offsets[dest]); e = s + int(counts[dest])
            # Empaqueter : [TT(nlev2,nc), TD(nlev2,nc), P2(nlev2,nc),
            #               U(nlev3,nc),  V(nlev3,nc),  P3(nlev3,nc)]
            buf = np.ascontiguousarray(
                np.concatenate([
                    TT_all[:, s:e], TD_all[:, s:e], P2_all[:, s:e],
                    U_all[:,  s:e], V_all[:,  s:e], P3_all[:, s:e],
                ], axis=0))   # (2*nlev2 + 3*nlev3, ncols)
            COMM.Send(buf, dest=dest, tag=0)

        # Rank 0 garde sa propre tranche
        s0 = int(offsets[0]); e0 = s0 + int(counts[0])
        TT_my = TT_all[:, s0:e0]; TD_my = TD_all[:, s0:e0]
        P2_my = P2_all[:, s0:e0]; U_my  = U_all[:,  s0:e0]
        V_my  = V_all[:,  s0:e0]; P3_my = P3_all[:, s0:e0]
        del TT_all, TD_all, P2_all, U_all, V_all, P3_all

    else:
        # Recevoir le profil complet depuis rank 0
        nc   = my_ncols
        n_buf = 2*nlev2 + 3*nlev3 + nlev3   # = nlev2*2 + nlev3*3 + nlev3
        # Correction : 3 var × nlev2 + 3 var × nlev3
        n_buf = nlev2 * 3 + nlev3 * 3
        buf  = np.empty((n_buf, nc), dtype=np.float32)
        COMM.Recv(buf, source=0, tag=0)
        TT_my = buf[:nlev2]
        TD_my = buf[nlev2:2*nlev2]
        P2_my = buf[2*nlev2:3*nlev2]
        U_my  = buf[3*nlev2:3*nlev2+nlev3]
        V_my  = buf[3*nlev2+nlev3:3*nlev2+2*nlev3]
        P3_my = buf[3*nlev2+2*nlev3:3*nlev2+3*nlev3]

    # ── Calcul local (chaque rank à son propre rythme) ────────────────
    out_local = compute_indices_slice(TT_my, TD_my, P2_my, U_my, V_my)
    del TT_my, TD_my, P2_my, U_my, V_my, P3_my

    # Empaqueter tous les résultats en un seul tableau
    n_vars = len(VARS_COMPUTE)
    fv_arr = np.array([fv for name,_,_,fv in THERMO_VARS
                       if name in VARS_COMPUTE], dtype=np.float32)
    res_buf = np.stack([
        out_local.get(name, np.full(my_ncols, fv_arr[i], dtype=np.float32))
        for i, name in enumerate(VARS_COMPUTE)
    ], axis=0)  # (n_vars, my_ncols)

    # ── Collecte sur rank 0 via Send/Recv point-à-point ───────────────
    if RANK == 0:
        # Initialiser le tableau complet
        full_buf = np.empty((n_vars, N), dtype=np.float32)
        for i, fv in enumerate(fv_arr):
            full_buf[i, :] = fv
        # Copier la tranche locale du rank 0
        s0 = int(offsets[0]); e0 = s0 + int(counts[0])
        full_buf[:, s0:e0] = res_buf

        # Recevoir des workers dans l'ordre
        for src in range(1, SIZE):
            s = int(offsets[src]); e = s + int(counts[src])
            recv = np.empty((n_vars, int(counts[src])), dtype=np.float32)
            COMM.Recv(recv, source=src, tag=1)
            full_buf[:, s:e] = recv

        result = {name: full_buf[i].reshape(nrlat, nrlon)
                  for i, name in enumerate(VARS_COMPUTE)}
    else:
        COMM.Send(res_buf, dest=0, tag=1)
        result = None

    if RANK == 0:
        zeros2d = np.zeros((nrlat, nrlon), dtype=np.float32)

        # PC = PR - AE [kg/m²]
        pc2d = zeros2d.copy()
        pr2d = zeros2d.copy()
        if pm_path is not None and Path(pm_path).exists():
            pc2d = _read_pc(Path(pm_path), nrlat, nrlon)
            # PR brut [m/s] pour les produits PRxCAP
            try:
                import xarray as xr
                ds_pm = xr.open_dataset(str(pm_path), engine="fstd")
                if "PR" in ds_pm:
                    arr = ds_pm["PR"].isel(time=0).values.astype(np.float32)
                    while arr.ndim > 2:
                        arr = arr[0]
                    pr2d = np.maximum(arr, 0.).astype(np.float32)
                ds_pm.close()
            except Exception:
                pass

        result["PC"] = pc2d

        # Remplacer NaN par 0 pour CAPE/CIN :
        # MetPy retourne NaN pour colonnes stables (pas de LFC) → on veut 0
        for cape_var in ("CAPE", "CIN", "CAPE_SB", "CIN_SB",
                         "CAPE_MU", "CIN_MU", "CAPE_ML", "CIN_ML", "DCAPE"):
            if cape_var in result:
                result[cape_var] = np.nan_to_num(
                    result[cape_var], nan=0.0).astype(np.float32)

        # Alias CAPE = CAPE_SB (après nan_to_num)
        result["CAPE"] = result["CAPE_SB"].copy()
        result["CIN"]  = result["CIN_SB"].copy()

        # Produits avec PC = PR - AE [kg/m²]
        # nan_to_num sur CAPE déjà fait → pas de propagation NaN
        result["CAPExPC"]    = (result["CAPE_SB"] * pc2d).astype(np.float32)
        result["CAPE_SBxPC"] = (result["CAPE_SB"] * pc2d).astype(np.float32)
        result["CAPE_MUxPC"] = (result["CAPE_MU"] * pc2d).astype(np.float32)
        result["CAPE_MLxPC"] = (result["CAPE_ML"] * pc2d).astype(np.float32)
        # Produits avec PR brut [m/s]
        result["CAPExPR"]    = (result["CAPE_SB"] * pr2d).astype(np.float32)
        result["CAPE_SBxPR"] = (result["CAPE_SB"] * pr2d).astype(np.float32)
        result["CAPE_MUxPR"] = (result["CAPE_MU"] * pr2d).astype(np.float32)
        result["CAPE_MLxPR"] = (result["CAPE_ML"] * pr2d).astype(np.float32)
        result["time"]       = meta["time"]
        return result
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Écriture netCDF streaming
# ─────────────────────────────────────────────────────────────────────────────

def open_nc_streaming(out_path, nrlat, nrlon, lat2d, lon2d, member):
    import netCDF4 as nc4
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds = nc4.Dataset(str(out_path), "w", format="NETCDF4")
    ds.createDimension("time", None)
    ds.createDimension("y",    nrlat)
    ds.createDimension("x",    nrlon)

    t_v = ds.createVariable("time", "f8", ("time",))
    t_v.units = "hours since 1970-01-01 00:00:00"
    t_v.calendar = "standard"

    for name, ln, u, fv in THERMO_VARS:
        v = ds.createVariable(name, "f4", ("time","y","x"),
                              fill_value=np.float32(fv),
                              zlib=True, complevel=4)
        v.long_name = ln; v.units = u; v.coordinates = "lat lon"

    lat_v = ds.createVariable("lat", "f4", ("y","x"))
    lon_v = ds.createVariable("lon", "f4", ("y","x"))
    lat_v.units = "degrees_north"; lat_v.standard_name = "latitude"
    lon_v.units = "degrees_east";  lon_v.standard_name = "longitude"
    lat_v[:] = lat2d; lon_v[:] = lon2d

    ds.title       = f"Indices de convection MetPy — ucd 2.5km — {member}"
    ds.institution = "UQAM / Ouranos"
    ds.Conventions = "CF-1.8"
    ds.member      = member
    ds.method      = ("MetPy 1.7.1; niveaux hybrides sigma-ln GEM5; "
                      "interpolation log-linéaire vers niveaux isobares")
    ds.parallel    = f"MPI — {SIZE} ranks (Scatterv niveau par niveau)"
    return ds


def write_nc_timestep(ds_nc4, t_idx, result):
    epoch   = np.datetime64("1970-01-01T00:00:00")
    t_hours = float((result["time"] - epoch) / np.timedelta64(1, "h"))
    ds_nc4["time"][t_idx] = t_hours
    for name, _, _, _ in THERMO_VARS:
        if name in result:
            ds_nc4[name][t_idx] = result[name]
    ds_nc4.sync()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dm",      type=Path)
    mode.add_argument("--dm_dir",  type=Path)
    mode.add_argument("--dm_list", type=str, nargs="+")
    p.add_argument("--pm",      type=Path, default=None)
    p.add_argument("--pm_dir",  type=Path, default=None)
    p.add_argument("--pm_list", type=str,  nargs="+", default=None)
    p.add_argument("--date",    type=str,  default=None)
    p.add_argument("--out",     type=Path, required=True)
    p.add_argument("--member",  type=str,  default="ucd")
    return p.parse_args()


def main():
    args = parse_args()

    if RANK == 0:
        if args.dm:
            dm_files = [str(args.dm)]
            pm_files = [str(args.pm)] if args.pm else [None]
        elif args.dm_list:
            dm_files = [str(f) for f in args.dm_list]
            pm_files = [str(f) for f in args.pm_list] \
                       if args.pm_list else [None]*len(dm_files)
        else:
            if args.date is None:
                log.error("--date requis avec --dm_dir"); MPI.Finalize(); sys.exit(1)
            dm_list  = find_hourly_files(args.dm_dir, "dm", args.date)
            dm_files = [str(f) for f in dm_list]
            pm_files = [None]*len(dm_files)
            if args.pm_dir:
                pm_map   = {get_hour(f): str(f)
                            for f in find_hourly_files(args.pm_dir,"pm",args.date)}
                pm_files = [pm_map.get(get_hour(Path(f))) for f in dm_files]

        nfiles = len(dm_files)
        log.info("═"*60)
        log.info("Simulation : %s   Fichiers : %d   Ranks : %d",
                 args.member, nfiles, SIZE)
        log.info("Indices : %d variables de sortie", len(THERMO_VARS))
    else:
        dm_files = pm_files = None
        nfiles   = None

    dm_files = COMM.bcast(dm_files, root=0)
    pm_files = COMM.bcast(pm_files, root=0)
    nfiles   = COMM.bcast(nfiles,   root=0)

    ds_nc4 = None

    for i in range(nfiles):
        dm_f = Path(dm_files[i])
        pm_f = pm_files[i]

        if RANK == 0:
            log.info("Fichier %d/%d : %s", i+1, nfiles, dm_f.name)
            meta = _read_metadata(dm_f)
        else:
            meta = None

        meta   = COMM.bcast(meta, root=0)
        result = process_one_hour(dm_f, pm_f, meta)

        if RANK == 0:
            if ds_nc4 is None:
                ds_nc4 = open_nc_streaming(
                    args.out, meta["nrlat"], meta["nrlon"],
                    meta["lat"], meta["lon"], args.member)
                log.info("Fichier netCDF ouvert : %s", args.out)

            write_nc_timestep(ds_nc4, i, result)
            log.info("  CAPE=%.1f  LI_p5=%.1f  KI=%.1f  PW=%.1f  CAPExPC=%.1f  [t=%d]",
                     result["CAPE"].max(),
                     np.nanpercentile(result["LI"], 5),
                     result["KI"].max(),
                     result["PW"].max(),
                     result["CAPExPC"].max(), i)
            del result

    if RANK == 0 and ds_nc4 is not None:
        ds_nc4.close()
        sz = args.out.stat().st_size / 1e6
        log.info("Terminé — %d pas de temps. (%.1f Mo)", nfiles, sz)

    MPI.Finalize()


if __name__ == "__main__":
    main()
