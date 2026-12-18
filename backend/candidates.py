"""
@file candidates.py
@brief Génération de parcours candidats + extraction de features pour le classement (learning-to-rank)
@details Pour une demande (position + préférences), AMICI ne génère plus UN parcours mais N candidats :
         - plusieurs points de départ : la position de l'utilisateur + des zones de départ
           issues d'un DBSCAN sur les lieux OSM (collect_osm.py -> data/lieux_lyon_osm.csv)
         - plusieurs variantes (seed) par départ
         - les parcours du catalogue GPX (backend/routes/, catalog.py) proches et de distance compatible
         Chaque candidat reçoit un vecteur de features (écart de distance, D+/km, part nature,
         virages/km, distance au départ...) utilisé :
         - aujourd'hui par heuristic_score() (baseline sans apprentissage)
         - demain par le modèle de ranking entraîné sur ml/synth_dataset.py puis sur les vrais retours.
"""

from __future__ import annotations

import csv
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from routing import _haversine_km, generate_route_data

# Lieux OSM de la ville servie (python collect_osm.py --output backend/data/lieux_lyon_osm.csv)
DEFAULT_PLACES_CSV = os.getenv(
    "AMICI_PLACES_CSV", os.path.join(os.path.dirname(__file__), "data", "lieux_lyon_osm.csv")
)

DEFAULT_PREFS: Dict[str, Any] = {
    "distance_km": 8.0,
    "terrain": "trail",          # "trail" | "route"
    "ambiance": "indifferent",   # "nature" | "urbain" | "indifferent"
    "dplus_max": None,           # D+ total max (m), None = pas de contrainte
    "max_start_km": 3.0,         # distance max acceptée pour rejoindre un départ
}

# Ordre stable des features numériques (le modèle de ranking s'appuiera dessus)
FEATURE_NAMES: List[str] = [
    "distance_km",
    "dist_error_rel",
    "dplus_m",
    "dplus_per_km",
    "nature_share",
    "turns_per_km",
    "start_offset_km",
    "start_is_user",
    "start_is_nature",
    "start_is_sport",
    "start_is_acces",
    "loop_closed",
    "is_catalog",       # parcours existant du catalogue GPX (vs boucle générée)
    "terrain_match",    # terrain du parcours == terrain demandé (toujours 1 pour une boucle générée)
]

CATALOG_MAX_DIST_ERROR = 0.5  # un parcours catalogue n'est proposé que si sa distance est à ±50 % de la demande

NATURE_RADIUS_KM = 0.25   # un point du tracé est "nature" s'il est à < 250 m d'un parc/jardin/réserve
TURN_ANGLE_DEG = 60.0     # changement de cap compté comme un virage
RESAMPLE_STEP_KM = 0.05   # ré-échantillonnage tous les 50 m avant de compter les virages


# --------------------------------------------------------------------------------------
# 1. Lieux OSM et zones de départ (DBSCAN)
# --------------------------------------------------------------------------------------
def load_places(csv_path: str = DEFAULT_PLACES_CSV) -> List[Dict[str, Any]]:
    """
    Charge le CSV produit par collect_osm.py. Renvoie [] si le fichier n'existe pas.
    Les jardins sans nom (~3 150 à Lyon, ~1 400 à Angers, quasi tous privés) sont ignorés : ils faussent nature_share.
    """
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    places = []
    for r in rows:
        if r.get("primary_type") == "garden" and not r.get("name"):
            continue
        try:
            places.append({
                "place_id": r["place_id"],
                "name": r.get("name") or None,
                "lat": float(r["lat"]),
                "lon": float(r["lng"]),
                "category": r.get("category") or "autre",
                "type": r.get("primary_type") or "",
            })
        except (KeyError, ValueError):
            continue
    return places


def cluster_start_points(
    places: Sequence[Dict[str, Any]],
    eps_km: float = 0.35,
    min_samples: int = 3,
) -> List[Dict[str, Any]]:
    """
    Regroupe les lieux en zones de départ avec DBSCAN (métrique haversine).
    Les points isolés (bruit DBSCAN) restent des départs à part entière : un parc seul est un bon départ.
    Sans scikit-learn, chaque lieu devient sa propre zone.
    """
    if not places:
        return []

    labels: List[int]
    try:
        import numpy as np
        from sklearn.cluster import DBSCAN

        coords = np.radians([[p["lat"], p["lon"]] for p in places])
        labels = DBSCAN(
            eps=eps_km / 6371.0088, min_samples=min_samples,
            metric="haversine", algorithm="ball_tree",
        ).fit(coords).labels_.tolist()
    except ImportError:
        labels = [-1] * len(places)

    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for idx, (p, lab) in enumerate(zip(places, labels)):
        key = ("noise", idx) if lab == -1 else ("cluster", lab)
        groups.setdefault(key, []).append(p)

    zones = []
    for key, members in groups.items():
        cats = Counter(m["category"] for m in members)
        main_cat = cats.most_common(1)[0][0]
        # nom de zone : lieu nommé de la catégorie dominante en priorité (évite "Parking X" pour une zone nature)
        names = Counter(m["name"] for m in members if m["name"] and m["category"] == main_cat) \
            or Counter(m["name"] for m in members if m["name"])
        zones.append({
            "zone_id": f"{key[0]}:{key[1]}",
            "lat": round(sum(m["lat"] for m in members) / len(members), 6),
            "lon": round(sum(m["lon"] for m in members) / len(members), 6),
            "size": len(members),
            "category": main_cat,
            "categories": dict(cats),
            "name": names.most_common(1)[0][0] if names else None,
        })
    return zones


_ZONES_CACHE: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}


def load_start_points(csv_path: str = DEFAULT_PLACES_CSV) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Renvoie (zones_de_depart, lieux_nature), mis en cache par chemin de fichier."""
    if csv_path not in _ZONES_CACHE:
        places = load_places(csv_path)
        nature = [p for p in places if p["category"] == "nature"]
        _ZONES_CACHE[csv_path] = (cluster_start_points(places), nature)
    return _ZONES_CACHE[csv_path]


def pick_starts(
    lat: float,
    lon: float,
    zones: Sequence[Dict[str, Any]],
    prefs: Dict[str, Any],
    max_zones: int = 2,
) -> List[Dict[str, Any]]:
    """Départ utilisateur + jusqu'à max_zones zones proches, en favorisant l'ambiance demandée."""
    starts = [{"lat": lat, "lon": lon, "category": "user", "name": "Votre position", "offset_km": 0.0}]
    max_km = float(prefs.get("max_start_km") or 0)
    if max_km <= 0 or not zones:
        return starts

    wanted = {"nature": "nature", "urbain": "acces"}.get(prefs.get("ambiance"), None)
    near = []
    for z in zones:
        d = _haversine_km(lat, lon, z["lat"], z["lon"])
        if 0.2 < d <= max_km:  # < 200 m : doublon avec la position de l'utilisateur
            bonus = 1.0 if (wanted and z["category"] == wanted) else 0.0
            # on préfère les zones riches (taille) et proches, avec bonus d'ambiance
            score = bonus + 0.15 * math.log1p(z["size"]) - 0.25 * d
            near.append((score, d, z))
    near.sort(key=lambda t: -t[0])

    for _, d, z in near[:max_zones]:
        starts.append({
            "lat": z["lat"], "lon": z["lon"], "category": z["category"],
            "name": z["name"], "offset_km": round(d, 3), "zone_id": z["zone_id"],
        })
    return starts


# --------------------------------------------------------------------------------------
# 2. Features d'un parcours
# --------------------------------------------------------------------------------------
class _GridIndex:
    """Index spatial minimal (grille ~1 km) pour tester rapidement 'proche d'un lieu nature'."""

    def __init__(self, points: Sequence[Dict[str, Any]], cell_deg: float = 0.01):
        self.cell = cell_deg
        self.grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for p in points:
            self.grid.setdefault(self._key(p["lat"], p["lon"]), []).append((p["lat"], p["lon"]))

    def _key(self, lat: float, lon: float) -> Tuple[int, int]:
        return int(math.floor(lat / self.cell)), int(math.floor(lon / self.cell))

    def has_within(self, lat: float, lon: float, radius_km: float) -> bool:
        ki, kj = self._key(lat, lon)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for plat, plon in self.grid.get((ki + di, kj + dj), ()):
                    if _haversine_km(lat, lon, plat, plon) <= radius_km:
                        return True
        return False


def _resample(coords_lon_lat: Sequence[Sequence[float]], step_km: float) -> List[Tuple[float, float]]:
    """Ré-échantillonne un tracé [lon, lat, ...] à pas ~constant (en lat, lon)."""
    if not coords_lon_lat:
        return []
    out = [(coords_lon_lat[0][1], coords_lon_lat[0][0])]
    acc = 0.0
    for a, b in zip(coords_lon_lat, coords_lon_lat[1:]):
        acc += _haversine_km(a[1], a[0], b[1], b[0])
        if acc >= step_km:
            out.append((b[1], b[0]))
            acc = 0.0
    return out


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(x, y)) % 360


def count_turns(coords_lon_lat: Sequence[Sequence[float]]) -> int:
    pts = _resample(coords_lon_lat, RESAMPLE_STEP_KM)
    turns = 0
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        delta = abs(_bearing(*a, *b) - _bearing(*b, *c)) % 360
        if min(delta, 360 - delta) >= TURN_ANGLE_DEG:
            turns += 1
    return turns


def compute_features(
    route: Dict[str, Any],
    prefs: Dict[str, Any],
    start: Dict[str, Any],
    nature_index: Optional[_GridIndex] = None,
) -> Dict[str, float]:
    coords = route["geojson"]["features"][0]["geometry"]["coordinates"]
    st = route["stats"]
    dist = float(st["distance_km"]) or 0.001
    target = float(prefs.get("distance_km") or DEFAULT_PREFS["distance_km"])

    if nature_index is not None and coords:
        sample = coords[:: max(1, len(coords) // 120)]  # ~120 points suffisent
        nature_share = sum(nature_index.has_within(c[1], c[0], NATURE_RADIUS_KM) for c in sample) / len(sample)
    else:
        nature_share = 0.0

    cat = start.get("category", "user")
    first, last = coords[0], coords[-1]
    return {
        "distance_km": round(dist, 3),
        "dist_error_rel": round(abs(dist - target) / target, 4),
        "dplus_m": float(st["elevation_gain_m"]),
        "dplus_per_km": round(st["elevation_gain_m"] / dist, 3),
        "nature_share": round(nature_share, 4),
        "turns_per_km": round(count_turns(coords) / dist, 3),
        "start_offset_km": float(start.get("offset_km", 0.0)),
        "start_is_user": float(cat == "user"),
        "start_is_nature": float(cat == "nature"),
        "start_is_sport": float(cat == "sport"),
        "start_is_acces": float(cat == "acces"),
        "loop_closed": float(_haversine_km(first[1], first[0], last[1], last[0]) < 0.1),
        "is_catalog": float(cat == "catalog"),
        "terrain_match": float(route.get("terrain", prefs.get("terrain")) == prefs.get("terrain")),
    }


def heuristic_score(features: Dict[str, float], prefs: Dict[str, Any]) -> float:
    """
    Baseline SANS apprentissage (à battre par le modèle de ranking).
    Plus le score est haut, mieux le parcours colle à la demande.
    """
    score = -3.0 * features["dist_error_rel"]
    dplus_max = prefs.get("dplus_max")
    if dplus_max:
        score -= 2.0 * max(0.0, features["dplus_m"] - dplus_max) / max(dplus_max, 1)
    ambiance = prefs.get("ambiance")
    if ambiance == "nature":
        score += 1.5 * features["nature_share"]
    elif ambiance == "urbain":
        score -= 1.0 * features["nature_share"]
    score -= 0.3 * features["start_offset_km"]
    score -= 0.05 * features["turns_per_km"]
    score -= 1.0 * (1.0 - features["terrain_match"])
    score += 0.2 * features["is_catalog"]  # parcours testés et choisis par un humain
    return round(score, 4)


# --------------------------------------------------------------------------------------
# 3. Parcours du catalogue GPX
# --------------------------------------------------------------------------------------
_CATALOG_CACHE: Optional[List[Dict[str, Any]]] = None


def load_catalog() -> List[Dict[str, Any]]:
    """Catalogue GPX (backend/routes/*.gpx), chargé une seule fois."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        from catalog import load_catalog_routes
        _CATALOG_CACHE = load_catalog_routes()
    return _CATALOG_CACHE


def pick_catalog_routes(
    lat: float,
    lon: float,
    catalog: Sequence[Dict[str, Any]],
    prefs: Dict[str, Any],
    max_routes: int = 2,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Parcours du catalogue dont le départ est à <= max_start_km et la distance à ±50 % de la demande.
    Renvoie [(start, route)] ; le terrain n'est PAS filtré (feature terrain_match, au modèle de trancher).
    """
    target = float(prefs.get("distance_km") or DEFAULT_PREFS["distance_km"])
    max_km = float(prefs.get("max_start_km") or 0)
    picked = []
    for route in catalog:
        d_start = _haversine_km(lat, lon, route["start"]["lat"], route["start"]["lon"])
        dist_err = abs(route["stats"]["distance_km"] - target) / target
        if d_start <= max_km and dist_err <= CATALOG_MAX_DIST_ERROR:
            picked.append((d_start, dist_err, route))
    picked.sort(key=lambda t: (t[1], t[0]))
    out = []
    for d_start, _, route in picked[:max_routes]:
        start = {"lat": route["start"]["lat"], "lon": route["start"]["lon"], "category": "catalog",
                 "name": route["name"], "offset_km": round(d_start, 3)}
        out.append((start, dict(route)))  # copie : on ajoute des clés par requête
    return out


# --------------------------------------------------------------------------------------
# 4. Génération des candidats
# --------------------------------------------------------------------------------------
RouteFn = Callable[..., Dict[str, Any]]


def generate_candidates(
    lat: float,
    lon: float,
    prefs: Optional[Dict[str, Any]] = None,
    n: int = 6,
    zones: Optional[Sequence[Dict[str, Any]]] = None,
    nature_places: Optional[Sequence[Dict[str, Any]]] = None,
    route_fn: RouteFn = generate_route_data,
    offline: bool = False,
    max_workers: int = 4,
    base_seed: int = 1,
    catalog: Optional[Sequence[Dict[str, Any]]] = None,
    max_catalog: int = 2,
) -> List[Dict[str, Any]]:
    """
    Génère n boucles candidates réparties entre la position de l'utilisateur et les zones de départ
    proches, + jusqu'à max_catalog parcours du catalogue GPX compatibles. Chaque candidat a ses
    features et son score baseline ; renvoyés triés par heuristic_score décroissant.
    zones / nature_places : si None, chargés depuis DEFAULT_PLACES_CSV.
    catalog : si None, catalogue backend/routes/ ; [] pour le désactiver.
    """
    prefs = {**DEFAULT_PREFS, **(prefs or {})}
    if zones is None or nature_places is None:
        default_zones, default_nature = load_start_points()
        zones = default_zones if zones is None else zones
        nature_places = default_nature if nature_places is None else nature_places
    nature_index = _GridIndex(nature_places) if nature_places else None

    starts = pick_starts(lat, lon, zones, prefs)
    # Round-robin : départ utilisateur, zone 1, zone 2, départ utilisateur (seed+1)...
    jobs = []
    for i in range(n):
        start = starts[i % len(starts)]
        seed = base_seed + i // len(starts)
        jobs.append((start, seed))

    def _run(job):
        start, seed = job
        try:
            route = route_fn(
                start_lat=start["lat"], start_lon=start["lon"],
                distance_km=prefs["distance_km"], terrain=prefs["terrain"],
                route_type="loop", seed=seed, offline=offline,
            )
        except Exception as e:  # un candidat en échec ne doit pas faire tomber les autres
            print(f"[Candidates] échec départ={start.get('name')} seed={seed}: {e}")
            return None
        return start, seed, route

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs) or 1))) as pool:
        results = [r for r in pool.map(_run, jobs) if r is not None]

    catalog = load_catalog() if catalog is None else catalog
    for start, route in pick_catalog_routes(lat, lon, catalog, prefs, max_catalog):
        results.append((start, None, route))

    candidates = []
    for idx, (start, seed, route) in enumerate(results):
        feats = compute_features(route, prefs, start, nature_index)
        route["candidate_id"] = idx
        route["start_point"] = {k: start.get(k) for k in ("lat", "lon", "category", "name", "offset_km")}
        route["features"] = feats
        route["score"] = heuristic_score(feats, prefs)
        route["score_source"] = "heuristic"
        candidates.append(route)

    candidates.sort(key=lambda r: -r["score"])
    return candidates
