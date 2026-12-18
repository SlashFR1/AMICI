"""
@file synth_dataset.py
@brief Dataset synthétique pour entraîner le modèle de classement des parcours (learning-to-rank)
@details Démarrage à froid : on n'a pas encore de vrais retours utilisateurs (👍/👎, GPX téléchargé).
         On simule donc des coureurs avec des préférences CACHÉES (tolérance au D+, goût pour la nature,
         aversion aux virages...) qui ne donnent à AMICI que des préférences DÉCLARÉES (distance, terrain,
         ambiance, distance max au départ).
         Pour chaque demande, AMICI génère N candidats (backend/candidates.py : boucles générées + parcours
         du catalogue GPX backend/routes/ compatibles) ; une fonction d'utilité
         cachée + bruit simule le parcours choisi (téléchargé) et une pertinence graduée 0..3.

         Le modèle de ranking devra retrouver ces préférences cachées à partir des features :
         s'il ne bat pas heuristic_score sur ce dataset, inutile d'aller plus loin.

Usage
-----
    python ml/synth_dataset.py                          # 2000 demandes à Lyon, moteur démo (hors-ligne, ~1 min)
    python ml/synth_dataset.py --engine reel --queries 300
        # vrais tracés OSRM + altitudes Open-Meteo, mis en cache dans ml/data/route_cache_<ville>.jsonl
        # (API publiques gratuites : rester raisonnable sur --queries, relancer réutilise le cache)

Prérequis : python collect_osm.py --output backend/data/lieux_lyon_osm.csv

Sortie : ml/data/synth_candidates_<ville>_<moteur>.csv (1 ligne = 1 candidat, groupé par query_id)
         + synth_meta_<ville>_<moteur>.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import threading
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
sys.path.insert(0, os.path.join(HERE, ".."))

from candidates import FEATURE_NAMES, generate_candidates, load_catalog, load_start_points  # noqa: E402
from collect_osm import CITIES, DEFAULT_CITY  # noqa: E402
from routing import generate_route_data  # noqa: E402

CITY = DEFAULT_CITY            # "lyon" : lieux OSM + catalogue GPX backend/routes/
CENTER = CITIES[CITY]["center"]
HOME_RADIUS_KM = 6.0           # domiciles des coureurs simulés autour du centre

NIVEAUX = {
    #                proba, distances cibles (km),       tolérance D+ (m/km) moyenne, écart-type
    "debutant":      (0.35, [3, 5, 6, 8],                 6.0, 2.0),
    "intermediaire": (0.40, [5, 8, 10, 12, 15],          12.0, 4.0),
    "confirme":      (0.25, [10, 12, 15, 18, 21],        25.0, 8.0),
}

# Poids de l'utilité cachée (sauvegardés dans synth_meta.json pour analyser le modèle plus tard)
WEIGHTS = {
    "distance": 1.0,     # pénalité quadratique de l'écart relatif, normalisé par la tolérance du coureur
    "dplus": 1.5,        # pénalité au-delà de la tolérance D+/km
    "nature": 1.2,       # nature_affinity * nature_share
    "turns": 0.3,        # turn_aversion * virages/km
    "start_over": 1.0,   # km au-delà de la distance max acceptée pour rejoindre le départ
    "start": 0.2,        # coût de chaque km pour rejoindre le départ
    "not_loop": 2.0,     # boucle qui ne revient pas au départ
    "terrain": 0.8,      # parcours catalogue sur un autre terrain que celui demandé
    "catalog": 1.0,      # hidden_catalog_affinity * is_catalog (parcours "testés" appréciés ou non)
    "noise": 0.3,        # échelle du bruit de Gumbel (choix humain imparfait)
}
REJECT_ALL_BELOW = -1.5  # si même le meilleur candidat est sous ce seuil : "propose autre chose" (aucun choix)


# --------------------------------------------------------------------------------------
# Coureurs synthétiques
# --------------------------------------------------------------------------------------
def _random_point_in_disk(rng: random.Random, center, radius_km):
    r = radius_km * math.sqrt(rng.random())
    a = rng.uniform(0, 2 * math.pi)
    lat = center[0] + (r * math.cos(a)) / 111.32
    lon = center[1] + (r * math.sin(a)) / (111.32 * math.cos(math.radians(center[0])))
    return round(lat, 5), round(lon, 5)


def sample_user(rng: random.Random, user_id: int) -> Dict[str, Any]:
    niveau = rng.choices(list(NIVEAUX), weights=[v[0] for v in NIVEAUX.values()])[0]
    _, distances, tol_mu, tol_sd = NIVEAUX[niveau]
    ambiance = rng.choices(["nature", "urbain", "indifferent"], weights=[0.5, 0.2, 0.3])[0]
    nature_affinity = {
        "nature": rng.uniform(0.5, 1.0),
        "urbain": rng.uniform(-1.0, -0.3),
        "indifferent": rng.uniform(-0.3, 0.4),
    }[ambiance]
    home_lat, home_lon = _random_point_in_disk(rng, CENTER, HOME_RADIUS_KM)
    return {
        "user_id": user_id,
        "niveau": niveau,
        "home_lat": home_lat,
        "home_lon": home_lon,
        "fav_distances": distances,
        # --- déclaré à AMICI ---
        "terrain": rng.choices(["trail", "route"], weights=[0.55, 0.45])[0],
        "ambiance": ambiance,
        "max_start_km": round(rng.uniform(0.5, 4.0), 1),
        "states_dplus_max": rng.random() < 0.4,  # 40 % précisent un D+ max
        # --- caché (ce que le modèle doit deviner) ---
        "hidden_dplus_tol_per_km": round(max(2.0, rng.gauss(tol_mu, tol_sd)), 2),
        "hidden_nature_affinity": round(nature_affinity, 3),
        "hidden_turn_aversion": round(rng.random(), 3),
        "hidden_dist_tolerance": round(rng.uniform(0.08, 0.25), 3),
        "hidden_catalog_affinity": round(rng.uniform(-0.2, 0.6), 3),
    }


def sample_request(rng: random.Random, user: Dict[str, Any]) -> Dict[str, Any]:
    target = rng.choice(user["fav_distances"])
    prefs = {
        "distance_km": float(target),
        "terrain": user["terrain"],
        "ambiance": user["ambiance"],
        "max_start_km": user["max_start_km"],
        "dplus_max": round(user["hidden_dplus_tol_per_km"] * target) if user["states_dplus_max"] else None,
    }
    # le coureur part de chez lui ou d'un peu plus loin (travail, sortie du week-end...)
    if rng.random() < 0.7:
        lat, lon = user["home_lat"], user["home_lon"]
    else:
        lat, lon = _random_point_in_disk(rng, (user["home_lat"], user["home_lon"]), 2.0)
    return {"lat": lat, "lon": lon, "prefs": prefs}


def hidden_utility(f: Dict[str, float], user: Dict[str, Any], prefs: Dict[str, Any]) -> float:
    w = WEIGHTS
    tol = user["hidden_dplus_tol_per_km"]
    u = -w["distance"] * (f["dist_error_rel"] / user["hidden_dist_tolerance"]) ** 2
    u -= w["dplus"] * max(0.0, f["dplus_per_km"] - tol) / tol
    u += w["nature"] * user["hidden_nature_affinity"] * f["nature_share"]
    u -= w["turns"] * user["hidden_turn_aversion"] * f["turns_per_km"]
    u -= w["start_over"] * max(0.0, f["start_offset_km"] - prefs["max_start_km"])
    u -= w["start"] * f["start_offset_km"]
    u -= w["not_loop"] * (1.0 - f["loop_closed"])
    u -= w["terrain"] * (1.0 - f["terrain_match"])
    u += w["catalog"] * user["hidden_catalog_affinity"] * f["is_catalog"]
    return u


def label_query(utilities: List[float], rng: random.Random) -> List[Dict[str, Any]]:
    """Choix simulé (argmax utilité + bruit de Gumbel) et pertinence graduée 0..3."""
    noisy = [u - WEIGHTS["noise"] * math.log(-math.log(rng.random() or 1e-12)) for u in utilities]
    best = max(range(len(noisy)), key=lambda i: noisy[i])
    reject_all = utilities[best] < REJECT_ALL_BELOW
    out = []
    for i, u in enumerate(utilities):
        if reject_all:
            rel = 0
        elif i == best:
            rel = 3
        elif u >= utilities[best] - 0.3:
            rel = 2
        elif u >= -1.0:
            rel = 1
        else:
            rel = 0
        out.append({"chosen": int(i == best and not reject_all), "label": rel, "reject_all": int(reject_all)})
    return out


# --------------------------------------------------------------------------------------
# Moteur de routage (démo hors-ligne, ou réel avec cache disque)
# --------------------------------------------------------------------------------------
class CachedRouteFn:
    """Enveloppe generate_route_data avec un cache JSONL : relancer le script ne refait pas les appels réseau."""

    def __init__(self, path: str, throttle_s: float = 0.5):
        self.path, self.throttle_s = path, throttle_s
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.hits = self.misses = 0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line)
                    self.cache[item["key"]] = item["route"]

    @staticmethod
    def _key(start_lat, start_lon, distance_km, terrain, seed, **_):
        return f"{start_lat:.4f},{start_lon:.4f},{float(distance_km):.1f},{terrain},{seed}"

    def __call__(self, **kw):
        key = self._key(**kw)
        with self.lock:
            if key in self.cache:
                self.hits += 1
                return dict(self.cache[key])
        route = generate_route_data(**kw)
        slim = {k: v for k, v in route.items() if k not in ("gpx_xml", "elevation_profile")}
        with self.lock:
            self.misses += 1
            if route["source"] != "demo-offline":  # ne pas figer un échec réseau dans le cache
                self.cache[key] = slim
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "route": slim}) + "\n")
        time.sleep(self.throttle_s)  # politesse envers OSRM / Open-Meteo publics
        return dict(slim)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
USER_COLS = ["niveau", "terrain", "ambiance", "max_start_km",
             "hidden_dplus_tol_per_km", "hidden_nature_affinity",
             "hidden_turn_aversion", "hidden_dist_tolerance", "hidden_catalog_affinity"]
PREF_COLS = ["pref_distance_km", "pref_dplus_max"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=int, default=2000, help="nombre de demandes simulées")
    ap.add_argument("--users", type=int, default=None, help="nombre de coureurs (défaut : queries / 5)")
    ap.add_argument("--candidates", type=int, default=6, help="candidats par demande")
    ap.add_argument("--engine", choices=["demo", "reel"], default="demo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", help="défaut : ml/data/synth_candidates_<ville>_<moteur>.csv")
    ap.add_argument("--no-catalog", action="store_true", help="sans les parcours du catalogue GPX")
    args = ap.parse_args(argv)
    args.out = args.out or os.path.join(HERE, "data", f"synth_candidates_{CITY}_{args.engine}.csv")

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    zones, nature = load_start_points()
    if not zones:
        print(f"ATTENTION : backend/data/lieux_{CITY}_osm.csv absent -> départs = position utilisateur uniquement.\n"
              f"  Lancez : python collect_osm.py --city {CITY} --output backend/data/lieux_{CITY}_osm.csv",
              file=sys.stderr)
    catalog = [] if args.no_catalog else load_catalog()

    offline = args.engine == "demo"
    route_fn = generate_route_data if offline else CachedRouteFn(os.path.join(HERE, "data", f"route_cache_{CITY}.jsonl"))

    n_users = args.users or max(1, args.queries // 5)
    users = [sample_user(rng, uid) for uid in range(n_users)]

    columns = (["query_id", "user_id", "candidate_id"] + USER_COLS + PREF_COLS + FEATURE_NAMES
               + ["source", "heuristic_score", "utility", "label", "chosen", "reject_all"])
    n_rows = n_reject = heur_top1 = q_with_catalog = catalog_chosen = 0
    t0 = time.time()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for qid in range(args.queries):
            user = rng.choice(users)
            req = sample_request(rng, user)
            cands = generate_candidates(
                req["lat"], req["lon"], req["prefs"], n=args.candidates,
                zones=zones, nature_places=nature, route_fn=route_fn, offline=offline,
                max_workers=2 if not offline else 4, base_seed=rng.randint(1, 50),
                catalog=catalog,
            )
            if not cands:
                continue
            utils = [hidden_utility(c["features"], user, req["prefs"]) for c in cands]
            labels = label_query(utils, rng)
            n_reject += labels[0]["reject_all"]
            # baseline : les candidats sont triés par heuristic_score -> le 1er est le choix heuristique
            heur_top1 += labels[0]["chosen"]
            q_with_catalog += any(c["features"]["is_catalog"] for c in cands)
            catalog_chosen += sum(lab["chosen"] for c, lab in zip(cands, labels) if c["features"]["is_catalog"])
            for c, u, lab in zip(cands, utils, labels):
                row = {"query_id": qid, "user_id": user["user_id"], "candidate_id": c["candidate_id"],
                       **{k: user[k] for k in USER_COLS},
                       "pref_distance_km": req["prefs"]["distance_km"],
                       "pref_dplus_max": req["prefs"]["dplus_max"] if req["prefs"]["dplus_max"] is not None else "",
                       **c["features"], "source": c["source"], "heuristic_score": c["score"],
                       "utility": round(u, 4), **lab}
                writer.writerow(row)
                n_rows += 1
            if (qid + 1) % 100 == 0:
                print(f"  {qid + 1}/{args.queries} demandes ({time.time() - t0:.0f}s)")

    answered = args.queries - n_reject
    meta = {
        "queries": args.queries, "users": n_users, "candidates_per_query": args.candidates,
        "city": CITY, "engine": args.engine, "seed": args.seed, "rows": n_rows, "weights": WEIGHTS,
        "catalog_routes": len(catalog),
        "queries_with_catalog_candidate": round(q_with_catalog / max(args.queries, 1), 4),
        "catalog_chosen_rate": round(catalog_chosen / max(args.queries - n_reject, 1), 4),
        "reject_all_below": REJECT_ALL_BELOW, "niveaux": {k: v[1:] for k, v in NIVEAUX.items()},
        "feature_names": FEATURE_NAMES,
        "baseline_heuristic_top1": round(heur_top1 / max(answered, 1), 4),
        "reject_all_rate": round(n_reject / max(args.queries, 1), 4),
    }
    if isinstance(route_fn, CachedRouteFn):
        meta["cache"] = {"hits": route_fn.hits, "misses": route_fn.misses}
    meta_path = os.path.join(os.path.dirname(args.out),
                             os.path.basename(args.out).replace("synth_candidates", "synth_meta")
                             .rsplit(".", 1)[0] + ".json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"{n_rows} lignes -> {args.out} ({time.time() - t0:.0f}s)")
    print(f"Demandes avec au moins un parcours catalogue : {meta['queries_with_catalog_candidate']:.1%} "
          f"| catalogue choisi : {meta['catalog_chosen_rate']:.1%} des demandes satisfaites")
    print(f"Demandes rejetées en bloc (aucun candidat acceptable) : {meta['reject_all_rate']:.1%}")
    print(f"Baseline heuristique : top-1 = choix simulé dans {meta['baseline_heuristic_top1']:.1%} des cas "
          f"(hasard ≈ {1 / args.candidates:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
