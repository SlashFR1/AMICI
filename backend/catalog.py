"""
@file catalog.py
@brief Catalogue de parcours existants (.gpx dans backend/routes/) -> objets parcours AMICI
@details Extrait de app.py pour être importable sans FastAPI (candidates.py, scripts ML).
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

from routing import _compute_stats_and_profile

# --- CATALOGUE DE PARCOURS EXISTANTS (.GPX) ---
ROUTES_DIR = Path(__file__).resolve().parent / "routes"


def _strip_xml_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def parse_gpx_to_route_obj(gpx_xml: str, route_id: str, fallback_name: str = "Parcours GPX") -> Dict[str, Any]:
    """Convertit un texte GPX 1.1 en objet parcours complet (GeoJSON, stats, profil D+, difficulté)."""
    root = ET.fromstring(gpx_xml.encode("utf-8"))
    name = fallback_name
    desc = ""
    terrain_hint = ""
    coords_3d: List[List[float]] = []

    for elem in root.iter():
        tag = _strip_xml_ns(elem.tag)
        if tag == "name" and elem.text and name == fallback_name:
            name = elem.text.strip()
        elif tag == "desc" and elem.text and not desc:
            desc = elem.text.strip()
        elif tag == "type" and elem.text and not terrain_hint:
            terrain_hint = elem.text.strip().lower()
        elif tag in ("trkpt", "rtept"):
            lat = elem.attrib.get("lat")
            lon = elem.attrib.get("lon")
            if lat is None or lon is None:
                continue
            ele_val = 0.0
            for child in elem:
                if _strip_xml_ns(child.tag) == "ele" and child.text:
                    try:
                        ele_val = float(child.text.strip())
                    except ValueError:
                        ele_val = 0.0
            coords_3d.append([round(float(lon), 6), round(float(lat), 6), round(ele_val, 1)])

    if len(coords_3d) < 2:
        raise ValueError("Le fichier GPX doit contenir au moins 2 points.")

    stats, elevation_profile = _compute_stats_and_profile(coords_3d)
    d_plus = stats["elevation_gain_m"]
    dist_km = stats["distance_km"]

    terrain = "trail" if ("trail" in terrain_hint or d_plus >= 250) else "route"
    if d_plus >= 500 or dist_km >= 18:
        difficulty = "difficile"
    elif d_plus >= 150 or dist_km >= 9.5:
        difficulty = "intermediaire"
    else:
        difficulty = "facile"

    start_pt = {"lat": coords_3d[0][1], "lon": coords_3d[0][0]}
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "id": route_id,
                    "name": name,
                    "terrain": terrain,
                    "difficulty": difficulty,
                    "source": "catalog-gpx",
                    **stats,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords_3d,
                },
            }
        ],
    }

    return {
        "id": route_id,
        "name": name,
        "description": desc or f"Parcours {terrain} de {dist_km} km (+{d_plus} m D+).",
        "terrain": terrain,
        "difficulty": difficulty,
        "source": "catalog-gpx",
        "source_label": "Catalogue GPX existant",
        "start": start_pt,
        "stats": stats,
        "elevation_profile": elevation_profile,
        "geojson": geojson,
        "gpx_xml": gpx_xml,
    }


def load_catalog_routes() -> List[Dict[str, Any]]:
    """Charge automatiquement tous les fichiers .gpx présents dans backend/routes/."""
    routes: List[Dict[str, Any]] = []
    if not ROUTES_DIR.exists():
        return routes

    for gpx_file in sorted(ROUTES_DIR.glob("*.gpx")):
        try:
            xml_text = gpx_file.read_text(encoding="utf-8")
            route_id = gpx_file.stem
            route_obj = parse_gpx_to_route_obj(xml_text, route_id, fallback_name=route_id.replace("_", " ").title())
            routes.append(route_obj)
        except Exception as e:
            print(f"[Catalog GPX] Erreur lecture {gpx_file.name}: {e}")
    return routes
