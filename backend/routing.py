"""
@file routing.py
@brief Moteur d'itinéraires AMICI (OpenRouteService -> OSRM -> démo hors-ligne) + stats D+/D- + GPX
@details Extrait de app.py pour être importable sans FastAPI ni Gemini
         (utilisé par candidates.py et par les scripts ML hors-ligne).
"""

import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import requests

# --- 2. CONFIGURATION OPENROUTESERVICE (ROUTAGE RÉEL) ---
ORS_API_KEY = os.getenv("ORS_API_KEY")
if not ORS_API_KEY:
    print("INFO: ORS_API_KEY non définie. Le routage utilisera le fallback OSRM / démo.")


# --- UTILITAIRES GÉOMATIQUES, ROUTAGE & GPX ---
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _offset_lat_lon(lat: float, lon: float, north_km: float, east_km: float) -> Tuple[float, float]:
    new_lat = lat + (north_km / 111.32)
    cos_lat = max(math.cos(math.radians(lat)), 0.1)
    new_lon = lon + (east_km / (111.32 * cos_lat))
    return round(new_lat, 6), round(new_lon, 6)


def _compute_stats_and_profile(coords_lon_lat_ele: List[List[float]]) -> Tuple[Dict[str, Any], List[Dict[str, float]]]:
    """Calcule distance totale, D+, D-, min/max altitude et profil altimétrique échantillonné."""
    if len(coords_lon_lat_ele) < 2:
        return (
            {
                "distance_km": 0.0,
                "elevation_gain_m": 0,
                "elevation_loss_m": 0,
                "elevation_min_m": 0,
                "elevation_max_m": 0,
                "points_count": len(coords_lon_lat_ele),
            },
            [],
        )

    cum_dist = 0.0
    d_plus = 0.0
    d_minus = 0.0
    raw_profile: List[Dict[str, float]] = []
    elevations: List[float] = []

    first_ele = float(coords_lon_lat_ele[0][2]) if len(coords_lon_lat_ele[0]) > 2 else 0.0
    elevations.append(first_ele)
    raw_profile.append({"dist_km": 0.0, "ele_m": round(first_ele, 1)})
    last_sig_ele = first_ele
    threshold = 1.5 if len(coords_lon_lat_ele) > 25 else 0.0

    for i in range(1, len(coords_lon_lat_ele)):
        prev = coords_lon_lat_ele[i - 1]
        curr = coords_lon_lat_ele[i]
        cum_dist += _haversine_km(prev[1], prev[0], curr[1], curr[0])
        ele = float(curr[2]) if len(curr) > 2 else last_sig_ele
        elevations.append(ele)

        diff = ele - last_sig_ele
        if abs(diff) >= threshold:
            if diff > 0:
                d_plus += diff
            else:
                d_minus += abs(diff)
            last_sig_ele = ele

        raw_profile.append({"dist_km": round(cum_dist, 3), "ele_m": round(ele, 1)})

    # Sous-échantillonnage propre (~90 points max) pour un graphique SVG fluide
    max_pts = 90
    if len(raw_profile) > max_pts:
        step = (len(raw_profile) - 1) / (max_pts - 1)
        sampled = [raw_profile[round(i * step)] for i in range(max_pts)]
    else:
        sampled = raw_profile

    stats = {
        "distance_km": round(cum_dist, 2),
        "elevation_gain_m": round(d_plus),
        "elevation_loss_m": round(d_minus),
        "elevation_min_m": round(min(elevations)),
        "elevation_max_m": round(max(elevations)),
        "points_count": len(coords_lon_lat_ele),
    }
    return stats, sampled


def build_gpx_xml(name: str, coords_lon_lat_ele: List[List[float]]) -> str:
    """Génère un fichier GPX 1.1 valide (compatible Garmin, Strava, Coros, Suunto, Komoot)."""
    safe_name = xml_escape(name or "Parcours AMICI")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<gpx version="1.1" creator="AMICI Route Engine" '
        'xmlns="http://www.topografix.com/GPX/1/1">',
        "  <metadata>",
        f"    <name>{safe_name}</name>",
        f"    <time>{now_iso}</time>",
        "  </metadata>",
        "  <trk>",
        f"    <name>{safe_name}</name>",
        "    <trkseg>",
    ]

    for pt in coords_lon_lat_ele:
        lon, lat = pt[0], pt[1]
        ele = pt[2] if len(pt) > 2 else 0.0
        lines.append(
            f'      <trkpt lat="{lat:.6f}" lon="{lon:.6f}"><ele>{ele:.1f}</ele></trkpt>'
        )

    lines.extend([
        "    </trkseg>",
        "  </trk>",
        "</gpx>",
    ])
    return "\n".join(lines)


def _fetch_open_meteo_elevations(coords_lon_lat: List[List[float]]) -> Optional[List[float]]:
    """Enrichit une liste de points [lon, lat] avec des altitudes réelles via Open-Meteo (gratuit, sans clé)."""
    if not coords_lon_lat:
        return None
    # Open-Meteo accepte jusqu'à 100 points par requête -> échantillonnage puis interpolation linéaire
    total = len(coords_lon_lat)
    sample_count = min(total, 80)
    indices = [round(i * (total - 1) / max(sample_count - 1, 1)) for i in range(sample_count)]
    lats = ",".join(f"{coords_lon_lat[idx][1]:.5f}" for idx in indices)
    lons = ",".join(f"{coords_lon_lat[idx][0]:.5f}" for idx in indices)

    try:
        res = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={"latitude": lats, "longitude": lons},
            timeout=6,
        )
        if res.status_code != 200:
            return None
        sampled_eles = res.json().get("elevation")
        if not isinstance(sampled_eles, list) or len(sampled_eles) != len(indices):
            return None

        # Interpolation linéaire pour tous les points
        full_eles = [0.0] * total
        for seg_i in range(len(indices) - 1):
            i0, i1 = indices[seg_i], indices[seg_i + 1]
            e0, e1 = float(sampled_eles[seg_i]), float(sampled_eles[seg_i + 1])
            span = max(i1 - i0, 1)
            for k in range(i0, i1 + 1):
                t = (k - i0) / span
                full_eles[k] = round(e0 + (e1 - e0) * t, 1)
        full_eles[-1] = round(float(sampled_eles[-1]), 1)
        return full_eles
    except Exception:
        return None


def _route_via_ors(
    start_lat: float,
    start_lon: float,
    distance_km: float,
    terrain: str,
    seed: int,
    waypoints: Optional[List[List[float]]],
    route_type: str,
) -> Optional[Tuple[List[List[float]], str]]:
    """Appelle OpenRouteService (routage réel + boucles round_trip + élévation 3D)."""
    if not ORS_API_KEY:
        return None

    profile = "foot-hiking" if terrain in ("trail", "foret", "nature", "montagne") else "foot-walking"
    url = f"https://api.openrouteservice.org/v2/directions/{profile}/geojson"
    headers = {
        "Authorization": ORS_API_KEY,
        "Content-Type": "application/json",
    }

    if waypoints and len(waypoints) >= 1:
        # Format ORS : [lon, lat]
        ors_coords = [[start_lon, start_lat]] + [[wp[1], wp[0]] for wp in waypoints]
        if route_type == "loop" and (
            abs(ors_coords[-1][0] - start_lon) > 1e-4 or abs(ors_coords[-1][1] - start_lat) > 1e-4
        ):
            ors_coords.append([start_lon, start_lat])
        body: Dict[str, Any] = {
            "coordinates": ors_coords,
            "elevation": True,
        }
    else:
        body = {
            "coordinates": [[start_lon, start_lat]],
            "elevation": True,
            "options": {
                "round_trip": {
                    "length": int(max(1.0, min(distance_km, 60.0)) * 1000),
                    "points": 4 if distance_km >= 6 else 3,
                    "seed": max(1, seed),
                }
            },
        }

    try:
        res = requests.post(url, headers=headers, json=body, timeout=15)
        if res.status_code != 200:
            print(f"[ORS] HTTP {res.status_code}: {res.text[:200]}")
            return None
        data = res.json()
        features = data.get("features") or []
        if not features:
            return None
        coords = features[0].get("geometry", {}).get("coordinates") or []
        if len(coords) < 2:
            return None
        return coords, "openrouteservice"
    except Exception as e:
        print(f"[ORS] Erreur: {e}")
        return None


def _route_via_osrm_fallback(
    start_lat: float,
    start_lon: float,
    distance_km: float,
    seed: int,
    waypoints: Optional[List[List[float]]],
    route_type: str,
) -> Optional[Tuple[List[List[float]], str]]:
    """
    Fallback gratuit sans clé API : utilise OSRM public (vraies rues/chemins OpenStreetMap)
    + Open-Meteo Elevation pour un vrai profil altimétrique.
    """
    if waypoints and len(waypoints) >= 1:
        pts_lat_lon = [[start_lat, start_lon]] + [[wp[0], wp[1]] for wp in waypoints]
        if route_type == "loop":
            pts_lat_lon.append([start_lat, start_lon])
    else:
        # Génère 3 points cardinaux autour du départ pour former une vraie boucle d'environ distance_km
        radius_km = max(0.3, distance_km / 7.2)
        base_angle = (seed * 67) % 360
        pts_lat_lon = [[start_lat, start_lon]]
        for idx, offset_deg in enumerate([0, 115, 235]):
            rad = math.radians(base_angle + offset_deg)
            r = radius_km * (1.05 if idx == 1 else 0.92)
            p_lat, p_lon = _offset_lat_lon(start_lat, start_lon, r * math.cos(rad), r * math.sin(rad))
            pts_lat_lon.append([p_lat, p_lon])
        pts_lat_lon.append([start_lat, start_lon])

    coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in pts_lat_lon)
    url = f"https://router.project-osrm.org/route/v1/foot/{coord_str}"
    try:
        res = requests.get(
            url,
            params={"overview": "full", "geometries": "geojson"},
            timeout=10,
        )
        if res.status_code != 200:
            return None
        routes = res.json().get("routes") or []
        if not routes:
            return None
        coords_2d = routes[0].get("geometry", {}).get("coordinates") or []
        if len(coords_2d) < 2:
            return None

        eles = _fetch_open_meteo_elevations(coords_2d)
        if eles:
            coords_3d = [[pt[0], pt[1], eles[i]] for i, pt in enumerate(coords_2d)]
        else:
            coords_3d = [
                [pt[0], pt[1], round(120.0 + 25.0 * math.sin(i / max(len(coords_2d) / 6, 1)), 1)]
                for i, pt in enumerate(coords_2d)
            ]
        return coords_3d, "osrm-fallback"
    except Exception as e:
        print(f"[OSRM Fallback] Erreur: {e}")
        return None


def _route_via_offline_demo(
    start_lat: float,
    start_lon: float,
    distance_km: float,
    terrain: str,
    seed: int,
    waypoints: Optional[List[List[float]]],
    route_type: str,
) -> Tuple[List[List[float]], str]:
    """
    Fallback hors-ligne garanti (mode démo) : génère une boucle organique ou un tracé
    entre étapes avec un profil altimétrique réaliste, sans dépendance réseau.
    """
    coords_3d: List[List[float]] = []
    base_ele = 180.0 if terrain == "trail" else 65.0
    amp_ele = (45.0 + distance_km * 4.0) if terrain == "trail" else (10.0 + distance_km * 0.8)

    if waypoints and len(waypoints) >= 1:
        anchors = [[start_lat, start_lon]] + [[wp[0], wp[1]] for wp in waypoints]
        if route_type == "loop":
            anchors.append([start_lat, start_lon])

        total_steps_per_seg = 12
        idx_global = 0
        total_pts = (len(anchors) - 1) * total_steps_per_seg + 1
        for s in range(len(anchors) - 1):
            a_lat, a_lon = anchors[s]
            b_lat, b_lon = anchors[s + 1]
            for k in range(total_steps_per_seg):
                t = k / total_steps_per_seg
                lat = a_lat + (b_lat - a_lat) * t
                lon = a_lon + (b_lon - a_lon) * t
                ele = base_ele + amp_ele * math.sin(math.pi * idx_global / max(total_pts - 1, 1))
                coords_3d.append([round(lon, 6), round(lat, 6), round(ele, 1)])
                idx_global += 1
        end_lat, end_lon = anchors[-1]
        coords_3d.append([round(end_lon, 6), round(end_lat, 6), round(base_ele, 1)])
        return coords_3d, "demo-offline"

    # Boucle organique fermée de circonférence ≈ distance_km
    num_pts = 48
    radius_km = max(0.25, distance_km / (2 * math.pi))
    phase = (seed * 1.17) % (2 * math.pi)

    # Le cercle est décalé pour que le point (start_lat, start_lon) soit sur le bord de la boucle
    center_lat, center_lon = _offset_lat_lon(
        start_lat, start_lon, radius_km * math.cos(phase), radius_km * math.sin(phase)
    )

    for i in range(num_pts + 1):
        theta = phase + math.pi + (2 * math.pi * i / num_pts)
        # Légère ondulation organique nulle aux extrémités (pour refermer exactement au départ)
        envelope = math.sin(math.pi * i / num_pts)
        wobble = 1.0 + 0.14 * envelope * math.sin(3 * theta + seed)
        r = radius_km * wobble
        lat, lon = _offset_lat_lon(center_lat, center_lon, r * math.cos(theta), r * math.sin(theta))
        if i in (0, num_pts):
            lat, lon = start_lat, start_lon
        ele = (
            base_ele
            + amp_ele * math.sin(math.pi * i / num_pts)
            + (amp_ele * 0.25) * math.sin(3 * math.pi * i / num_pts + seed)
        )
        coords_3d.append([round(lon, 6), round(lat, 6), round(max(ele, 0.0), 1)])

    return coords_3d, "demo-offline"


def generate_route_data(
    start_lat: float,
    start_lon: float,
    distance_km: float = 8.0,
    terrain: str = "trail",
    route_type: str = "loop",
    seed: int = 1,
    waypoints: Optional[List[List[float]]] = None,
    name: Optional[str] = None,
    offline: bool = False,
) -> Dict[str, Any]:
    """
    Pipeline complet : ORS -> Fallback OSRM (OSM réel) -> Fallback démo hors-ligne + stats + GPX.
    offline=True saute ORS/OSRM (aucun appel réseau) : utile pour les tests et le dataset synthétique.
    """
    distance_km = max(1.0, min(float(distance_km), 60.0))
    terrain_norm = "trail" if str(terrain).lower() in ("trail", "foret", "forêt", "nature", "montagne") else "route"
    route_type_norm = "waypoints" if (waypoints and route_type == "waypoints") else "loop"

    result = None
    if not offline:
        result = _route_via_ors(start_lat, start_lon, distance_km, terrain_norm, seed, waypoints, route_type_norm)
    if result is None and not offline:
        result = _route_via_osrm_fallback(start_lat, start_lon, distance_km, seed, waypoints, route_type_norm)
    if result is None:
        result = _route_via_offline_demo(start_lat, start_lon, distance_km, terrain_norm, seed, waypoints, route_type_norm)

    coords_3d, source = result
    stats, elevation_profile = _compute_stats_and_profile(coords_3d)

    terrain_label = "Trail / Nature" if terrain_norm == "trail" else "Route / Urbain"
    route_name = name or f"Parcours {terrain_label} {stats['distance_km']} km"
    gpx_xml = build_gpx_xml(route_name, coords_3d)

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "name": route_name,
                    "terrain": terrain_norm,
                    "source": source,
                    **stats,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords_3d,
                },
            }
        ],
    }

    source_labels = {
        "openrouteservice": "OpenRouteService (sentiers & D+ réels)",
        "osrm-fallback": "Fallback OSM / OSRM (sans clé ORS)",
        "demo-offline": "Mode démo hors-ligne (ajoutez ORS_API_KEY pour le routage réel)",
    }

    return {
        "name": route_name,
        "source": source,
        "source_label": source_labels.get(source, source),
        "terrain": terrain_norm,
        "route_type": route_type_norm,
        "seed": seed,
        "start": {"lat": start_lat, "lon": start_lon},
        "waypoints": waypoints or [],
        "stats": stats,
        "elevation_profile": elevation_profile,
        "geojson": geojson,
        "gpx_xml": gpx_xml,
    }
