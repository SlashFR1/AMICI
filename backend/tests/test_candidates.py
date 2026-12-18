"""Tests hors-ligne de candidates.py (aucun appel réseau : moteur démo ou faux moteur)."""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ml"))

import candidates as cd  # noqa: E402

LAT, LON = 47.4784, -0.5632

PLACES = [
    # 3 parcs proches l'un de l'autre -> 1 cluster nature
    {"place_id": "a", "name": "Parc A", "lat": 47.4900, "lon": -0.5600, "category": "nature", "type": "park"},
    {"place_id": "b", "name": "Parc B", "lat": 47.4905, "lon": -0.5605, "category": "nature", "type": "park"},
    {"place_id": "c", "name": "Parking", "lat": 47.4902, "lon": -0.5598, "category": "acces", "type": "parking"},
    {"place_id": "d", "name": "Jardin", "lat": 47.4903, "lon": -0.5603, "category": "nature", "type": "garden"},
    # piste isolée -> bruit DBSCAN, gardée comme départ
    {"place_id": "e", "name": "Piste", "lat": 47.4650, "lon": -0.5700, "category": "sport", "type": "running_track"},
    # trop loin pour max_start_km=3
    {"place_id": "f", "name": "Loin", "lat": 47.6000, "lon": -0.5600, "category": "nature", "type": "park"},
]


def test_clustering_dbscan_et_nom_de_zone():
    zones = cd.cluster_start_points(PLACES)
    assert len(zones) == 3
    nature_zone = next(z for z in zones if z["size"] == 4)
    assert nature_zone["category"] == "nature"
    assert nature_zone["name"] != "Parking"  # nom pris dans la catégorie dominante


def test_load_places_ignore_jardins_sans_nom(tmp_path):
    p = tmp_path / "lieux.csv"
    p.write_text(
        "place_id,name,lat,lng,primary_type,types,address,category,dist_center_km,fetched_at\n"
        "osm:way/1,,47.47,-0.55,garden,garden,,nature,1,x\n"
        "osm:way/2,Jardin du Mail,47.47,-0.55,garden,garden,,nature,1,x\n",
        encoding="utf-8",
    )
    assert [x["name"] for x in cd.load_places(str(p))] == ["Jardin du Mail"]
    assert cd.load_places(str(tmp_path / "absent.csv")) == []


def test_pick_starts_respecte_distance_max_et_ambiance():
    zones = cd.cluster_start_points(PLACES)
    starts = cd.pick_starts(LAT, LON, zones, {"max_start_km": 3.0, "ambiance": "nature"})
    assert starts[0]["category"] == "user"
    assert len(starts) == 3
    assert starts[1]["category"] == "nature"  # bonus d'ambiance
    assert all(s["offset_km"] <= 3.0 for s in starts)
    assert len(cd.pick_starts(LAT, LON, zones, {"max_start_km": 0})) == 1


def test_count_turns():
    ligne_droite = [[LON + i * 0.001, LAT] for i in range(30)]
    assert cd.count_turns(ligne_droite) == 0
    zigzag = []
    for i in range(30):
        zigzag.append([LON + i * 0.001, LAT + (0.001 if i % 2 else 0)])
    assert cd.count_turns(zigzag) > 5


def test_generate_candidates_offline():
    zones = cd.cluster_start_points(PLACES)
    nature = [p for p in PLACES if p["category"] == "nature"]
    prefs = {"distance_km": 6, "ambiance": "nature"}
    cands = cd.generate_candidates(LAT, LON, prefs, n=6, zones=zones, nature_places=nature,
                                   offline=True, catalog=[])
    assert len(cands) == 6
    assert {c["source"] for c in cands} == {"demo-offline"}
    assert [c["score"] for c in cands] == sorted((c["score"] for c in cands), reverse=True)
    for c in cands:
        assert set(c["features"]) == set(cd.FEATURE_NAMES)
        assert 0.0 <= c["features"]["nature_share"] <= 1.0
        assert c["features"]["loop_closed"] == 1.0
        assert c["features"]["is_catalog"] == 0.0
        assert c["features"]["terrain_match"] == 1.0
    # 3 départs (utilisateur + 2 zones) x 2 variantes
    assert len({(c["start_point"]["lat"], c["seed"]) for c in cands}) == 6


def test_un_candidat_en_echec_ne_casse_pas_les_autres():
    calls = {"n": 0}

    def flaky(**kw):
        calls["n"] += 1
        if kw["seed"] == 2:
            raise RuntimeError("API down")
        return cd.generate_route_data(**kw)

    cands = cd.generate_candidates(LAT, LON, {}, n=4, zones=[], nature_places=[], route_fn=flaky,
                                   offline=True, catalog=[])
    assert calls["n"] == 4
    # sans zone : 4 variantes (seeds 1..4) depuis la position utilisateur, la seed 2 échoue
    assert sorted(c["seed"] for c in cands) == [1, 3, 4]


def _catalog_route(name, lat, lon, km, terrain="route"):
    """Faux parcours catalogue : boucle démo hors-ligne requalifiée en 'catalog-gpx'."""
    r = cd.generate_route_data(lat, lon, km, terrain=terrain, offline=True, name=name)
    r.update(id=name, source="catalog-gpx", terrain=terrain)
    return r


def test_catalogue_filtre_distance_depart_et_ecart_de_km():
    catalog = [
        _catalog_route("proche_ok", 47.480, -0.563, 8),         # ~0.2 km, 8 km -> retenu
        _catalog_route("proche_trop_long", 47.480, -0.563, 20),  # distance hors ±50 %
        _catalog_route("trop_loin", 47.600, -0.563, 8),          # départ à ~13 km
        _catalog_route("trail_proche", 47.479, -0.564, 7, terrain="trail"),
    ]
    prefs = {**cd.DEFAULT_PREFS, "distance_km": 8, "terrain": "route", "max_start_km": 3}
    picked = cd.pick_catalog_routes(LAT, LON, catalog, prefs, max_routes=5)
    assert [r["name"] for _, r in picked] == ["proche_ok", "trail_proche"]  # trié par écart de distance
    assert all(s["category"] == "catalog" for s, _ in picked)

    cands = cd.generate_candidates(LAT, LON, prefs, n=2, zones=[], nature_places=[],
                                   offline=True, catalog=catalog)
    cat = {c["name"]: c["features"] for c in cands if c["features"]["is_catalog"] == 1.0}
    assert set(cat) == {"proche_ok", "trail_proche"}
    assert cat["proche_ok"]["terrain_match"] == 1.0
    assert cat["trail_proche"]["terrain_match"] == 0.0
    assert len(cands) == 4
    assert "candidate_id" not in catalog[0]  # le catalogue partagé n'est pas modifié


def test_heuristique_prefere_la_bonne_distance():
    base = {k: 0.0 for k in cd.FEATURE_NAMES}
    bon = {**base, "dist_error_rel": 0.02}
    mauvais = {**base, "dist_error_rel": 0.4}
    assert cd.heuristic_score(bon, {}) > cd.heuristic_score(mauvais, {})


def test_utilite_synthetique_et_labels():
    import synth_dataset as sd

    rng = random.Random(0)
    user = sd.sample_user(rng, 0)
    user.update(hidden_dplus_tol_per_km=10.0, hidden_nature_affinity=1.0,
                hidden_turn_aversion=0.0, hidden_dist_tolerance=0.1)
    prefs = {"max_start_km": 2.0}
    base = {k: 0.0 for k in cd.FEATURE_NAMES}
    base["loop_closed"] = 1.0
    nature = {**base, "nature_share": 0.9}
    pentu = {**base, "dplus_per_km": 30.0}
    assert sd.hidden_utility(nature, user, prefs) > sd.hidden_utility(base, user, prefs) > \
        sd.hidden_utility(pentu, user, prefs)

    labels = sd.label_query([0.5, -0.2, -3.0], random.Random(1))
    assert sum(lab["chosen"] for lab in labels) == 1
    assert labels[2]["label"] == 0
    assert all(lab["reject_all"] for lab in sd.label_query([-5.0, -6.0], random.Random(1)))
