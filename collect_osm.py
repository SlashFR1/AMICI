"""
P1 - Collecte des lieux de départ « Running Solo » via OpenStreetMap (Overpass). Ville par défaut : Lyon.

Gratuit, sans clé, licence ODbL (citer « © contributeurs OpenStreetMap »).
Sortie : même schéma CSV que collect_places.py, pour que le DBSCAN ne change pas.

Usage
-----
    python collect_osm.py                         # télécharge et écrit lieux_lyon_osm.csv
    python collect_osm.py --city angers           # autre ville configurée dans CITIES
    python collect_osm.py --print-url             # affiche un lien à ouvrir dans le navigateur
    python collect_osm.py --input lyon.json       # convertit un fichier déjà téléchargé

Pour le backend : python collect_osm.py --output backend/data/lieux_lyon_osm.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import urllib.parse
from datetime import datetime, timezone

# centre (lat, lon) et rayon de collecte par ville
CITIES = {
    # Lyon : Bellecour/Presqu'île, 12 km pour inclure les Monts d'Or (catalogue GPX backend/routes/)
    "lyon": {"center": (45.7640, 4.8357), "radius_km": 12.0},
    "angers": {"center": (47.4784, -0.5632), "radius_km": 10.0},
}
DEFAULT_CITY = "lyon"
CENTER = CITIES[DEFAULT_CITY]["center"]
RADIUS_KM = CITIES[DEFAULT_CITY]["radius_km"]
ENDPOINT = "https://overpass-api.de/api/interpreter"

# tag OSM -> (catégorie, type lisible)
TAGS = {
    ("leisure", "park"): ("nature", "park"),
    ("leisure", "garden"): ("nature", "garden"),
    ("leisure", "nature_reserve"): ("nature", "nature_reserve"),
    ("leisure", "track"): ("sport", "running_track"),
    ("leisure", "pitch"): ("sport", "pitch"),
    ("leisure", "sports_centre"): ("sport", "sports_centre"),
    ("leisure", "stadium"): ("sport", "stadium"),
    ("leisure", "fitness_station"): ("sport", "fitness_station"),
    ("amenity", "parking"): ("acces", "parking"),
    ("railway", "station"): ("acces", "train_station"),
    ("public_transport", "station"): ("acces", "transit_station"),
}

COLUMNS = ["place_id", "name", "lat", "lng", "primary_type", "types", "address",
           "category", "dist_center_km", "fetched_at"]


def build_query(center=CENTER, radius_km=RADIUS_KM) -> str:
    r, (lat, lon) = int(radius_km * 1000), center
    lines = [f'  nwr["{k}"="{v}"](around:{r},{lat},{lon});' for k, v in TAGS]
    return "[out:json][timeout:120];\n(\n" + "\n".join(lines) + "\n);\nout center tags;"


def download_url(center=CENTER, radius_km=RADIUS_KM) -> str:
    return ENDPOINT + "?data=" + urllib.parse.quote(build_query(center, radius_km))


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def classify(tags: dict) -> tuple[str, str] | None:
    for (k, v), out in TAGS.items():
        if tags.get(k) == v:
            return out
    return None


def to_rows(data: dict, keep_unnamed_parking: bool = False,
            center=CENTER, radius_km=RADIUS_KM) -> list[dict]:
    rows, now = {}, datetime.now(timezone.utc).isoformat()
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        cls = classify(tags)
        if not cls:
            continue
        cat, typ = cls
        # ways/relations : Overpass renvoie un centre avec « out center »
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        if lat is None or lon is None:
            continue
        name = tags.get("name")
        if not name and typ in ("parking", "pitch") and not keep_unnamed_parking:
            continue  # des milliers de parkings/terrains sans nom = bruit pour le DBSCAN
        d = haversine_km(*center, lat, lon)
        if d > radius_km:
            continue
        pid = f"osm:{el['type']}/{el['id']}"
        addr = " ".join(filter(None, [tags.get("addr:housenumber"), tags.get("addr:street"),
                                      tags.get("addr:city")])) or None
        rows[pid] = {"place_id": pid, "name": name, "lat": round(lat, 6), "lng": round(lon, 6),
                     "primary_type": typ, "types": typ, "address": addr, "category": cat,
                     "dist_center_km": round(d, 3), "fetched_at": now}
    return sorted(rows.values(), key=lambda r: (r["category"], r["dist_center_km"]))


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=sorted(CITIES), default=DEFAULT_CITY)
    ap.add_argument("--input", help="fichier JSON Overpass déjà téléchargé")
    ap.add_argument("--output", help="défaut : lieux_<ville>_osm.csv")
    ap.add_argument("--print-url", action="store_true")
    ap.add_argument("--keep-unnamed", action="store_true",
                    help="garder parkings et terrains sans nom")
    args = ap.parse_args(argv)
    center, radius_km = CITIES[args.city]["center"], CITIES[args.city]["radius_km"]
    args.output = args.output or f"lieux_{args.city}_osm.csv"

    if args.print_url:
        print(download_url(center, radius_km))
        return 0

    if args.input:
        with open(args.input, encoding="utf-8") as f:
            data = json.load(f)
    else:
        import requests
        print("Téléchargement Overpass (peut prendre 30-60 s)…")
        r = requests.post(ENDPOINT, data={"data": build_query(center, radius_km)}, timeout=180,
                          headers={"User-Agent": "ESEO-SISE-IA-PoV/1.0"})
        if r.status_code != 200:
            print(f"Erreur Overpass {r.status_code} : {r.text[:300]}", file=sys.stderr)
            print("Plan B : python collect_osm.py --print-url, ouvre le lien, "
                  "enregistre le fichier puis relance avec --input.", file=sys.stderr)
            return 1
        data = r.json()

    rows = to_rows(data, args.keep_unnamed, center, radius_km)
    write_csv(rows, args.output)
    by_cat = {}
    for row in rows:
        by_cat[row["category"]] = by_cat.get(row["category"], 0) + 1
    print(f"{len(rows)} lieux -> {args.output} | par catégorie : {by_cat}")
    print("Cible cadrage : 500–1 500. Données © contributeurs OpenStreetMap (ODbL).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())