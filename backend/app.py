"""
@file app.py
@brief Service backend unifié pour AMICI (Gateway IA + Moteur d'Itinéraires & GPX)
@details API REST qui gère :
         - Les appels Gemini (Google) et modèles locaux (Ollama)
         - L'analyse de sentiment locale (DistilBERT)
         - La génération d'itinéraires réels (OpenRouteService + fallback OSRM/démo)
         - Le pilotage de carte par l'IA et l'export de fichiers .GPX avec profil D+/D-
@author AMICI Team
@version 3.0.0
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

load_dotenv()

# --- INITIALISATION FASTAPI ---
app = FastAPI(
    title="AMICI AI Gateway & Route Engine",
    version="3.0.0",
)

# --- CONFIGURATION CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. CONFIGURATION GEMINI (GOOGLE) ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
else:
    print("WARNING: GOOGLE_API_KEY non trouvée. Gemini nécessitera une clé API.")

# --- 2. MOTEUR D'ITINÉRAIRES (OpenRouteService / OSRM / démo) : voir routing.py ---
from routing import ORS_API_KEY, build_gpx_xml, generate_route_data  # noqa: E402
from catalog import load_catalog_routes, parse_gpx_to_route_obj  # noqa: E402
from candidates import generate_candidates  # noqa: E402


# --- 3. CONFIGURATION OLLAMA (LOCAL DOCKER) ---
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

# --- 4. CHARGEMENT DISTILBERT (ANALYSE SENTIMENT - OPTIONNEL) ---
classifier = None
try:
    from transformers import pipeline

    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )
    print("Modèle DistilBERT chargé avec succès !")
except Exception as e:
    print(f"Info DistilBERT non chargé : {e}")
    classifier = None


# --- MODÈLES DE DONNÉES (PYDANTIC) ---
class FileData(BaseModel):
    """Structure pour les fichiers/images envoyés."""
    mime_type: str = "application/octet-stream"
    data: str  # Base64
    fileName: Optional[str] = None
    isImage: Optional[bool] = None


class LocationData(BaseModel):
    """Point géographique (départ sur la carte)."""
    lat: float
    lon: float
    label: Optional[str] = None


class RouteGenerateRequest(BaseModel):
    """Requête directe de génération d'itinéraire depuis le panneau Carte."""
    start_lat: float
    start_lon: float
    distance_km: float = 8.0
    terrain: str = "trail"  # "trail" | "route"
    route_type: str = "loop"  # "loop" | "waypoints"
    seed: int = 1
    waypoints: Optional[List[List[float]]] = None  # [[lat, lon], ...]
    name: Optional[str] = None


class RouteCandidatesRequest(BaseModel):
    """Requête de génération de N parcours candidats classés selon les préférences."""
    start_lat: float
    start_lon: float
    n: int = 6
    distance_km: float = 8.0
    terrain: str = "trail"  # "trail" | "route"
    ambiance: str = "indifferent"  # "nature" | "urbain" | "indifferent"
    dplus_max: Optional[float] = None
    max_start_km: float = 3.0
    include_gpx: bool = False  # les GPX de N candidats alourdissent fortement la réponse


class GpxExportRequest(BaseModel):
    """Requête d'export GPX à partir d'une liste de points [lon, lat, ele]."""
    name: str = "Parcours AMICI"
    coordinates: List[List[float]]


class ChatRequest(BaseModel):
    """Modèle unifié pour toutes les demandes de chat AMICI."""
    message: str
    model: str = "gemini-text"
    history: List[Any] = []
    file: Optional[FileData] = None
    system_instruction: Optional[str] = None
    location: Optional[LocationData] = None
    waypoints: Optional[List[List[float]]] = None
    current_route: Optional[Dict[str, Any]] = None



def _detect_route_intent(
    user_msg: str,
    model_type: str,
    current_route: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Détermine si la demande utilisateur implique la création ou modification d'un parcours sur la carte.
    Utilise Gemini (si dispo) pour extraire finement les paramètres, avec fallback heuristique robuste.
    """
    msg_lower = user_msg.lower()
    route_keywords = (
        "parcours", "itinéraire", "itineraire", "boucle", "tracé", "trace", "gpx",
        "circuit", "sortie", "courir", "trail", "course", "variante", "raccourci",
        "allonge", "rallonge", "carte", "map", "km", "kilomètre", "kilometre",
    )
    has_keyword = any(kw in msg_lower for kw in route_keywords)
    if model_type != "amici-parcours" and not has_keyword:
        return None

    # Valeurs par défaut basées sur la route existante si présente
    prev_dist = float((current_route or {}).get("stats", {}).get("distance_km") or 8.0)
    prev_terrain = (current_route or {}).get("terrain") or "trail"
    prev_seed = int((current_route or {}).get("seed") or 1)

    # 1. Extraction fine via Gemini si clé API disponible
    if GOOGLE_API_KEY:
        try:
            extractor = genai.GenerativeModel(model_name=GEMINI_MODEL)
            extract_prompt = (
                "Analyse la demande utilisateur pour un assistant de création de parcours de course/trail.\n"
                f"Parcours actuel sur la carte : distance={prev_dist} km, terrain={prev_terrain}, seed={prev_seed}.\n"
                f"Message utilisateur : {user_msg}\n\n"
                "Réponds UNIQUEMENT par un JSON valide (sans markdown) avec les champs :\n"
                '{"should_generate": true/false, "distance_km": nombre, "terrain": "trail" ou "route", '
                '"seed": entier >= 1, "name": "titre court du parcours"}\n'
                "Règles :\n"
                "- should_generate = true si l'utilisateur demande de créer, tracer, générer, modifier, raccourcir, allonger ou proposer une variante d'itinéraire/parcours/boucle/GPX.\n"
                "- Si l'utilisateur demande 'plus court de 2 km', soustrais à la distance actuelle ; 'autre variante', incrémente seed.\n"
                "- Si l'utilisateur pose seulement une question générale sans demander de parcours, mets should_generate = false."
            )
            res = extractor.generate_content(extract_prompt)
            raw = (res.text or "").strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if parsed.get("should_generate"):
                    return {
                        "distance_km": float(parsed.get("distance_km") or prev_dist),
                        "terrain": "trail" if parsed.get("terrain") == "trail" else "route",
                        "seed": max(1, int(parsed.get("seed") or prev_seed)),
                        "name": parsed.get("name") or None,
                    }
                return None
        except Exception as e:
            print(f"[Route Intent Gemini] Fallback heuristique: {e}")

    # 2. Fallback heuristique (fonctionne aussi avec Ollama ou sans clé Gemini)
    action_words = (
        "crée", "cree", "génère", "genere", "trace", "fais", "propose", "boucle",
        "parcours", "itinéraire", "itineraire", "gpx", "variante", "raccourci", "allonge", "rallonge",
    )
    if model_type != "amici-parcours" and not any(w in msg_lower for w in action_words):
        return None

    distance_km = prev_dist
    dist_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:km|kilom)", msg_lower)
    if dist_match:
        val = float(dist_match.group(1).replace(",", "."))
        if any(w in msg_lower for w in ("plus court", "raccourci", "moins de", "retire")):
            distance_km = max(2.0, prev_dist - val)
        elif any(w in msg_lower for w in ("plus long", "allonge", "rallonge", "ajoute")):
            distance_km = min(50.0, prev_dist + val)
        else:
            distance_km = val
    elif any(w in msg_lower for w in ("plus court", "raccourci")):
        distance_km = max(2.0, prev_dist - 2.0)
    elif any(w in msg_lower for w in ("plus long", "allonge", "rallonge")):
        distance_km = min(50.0, prev_dist + 2.0)

    if any(w in msg_lower for w in ("route", "bitume", "ville", "urbain", "asphalte", "marathon")):
        terrain = "route"
    elif any(w in msg_lower for w in ("trail", "forêt", "foret", "nature", "montagne", "sentier", "bois")):
        terrain = "trail"
    else:
        terrain = prev_terrain

    seed = prev_seed + 1 if any(w in msg_lower for w in ("variante", "autre", "différent", "different", "nouveau")) else prev_seed
    return {"distance_km": distance_km, "terrain": terrain, "seed": seed, "name": None}


def _extract_history_messages(history: List[Any]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role", "user")
        if role not in ("user", "model", "assistant"):
            continue
        text = ""
        if isinstance(item.get("text"), str):
            text = item["text"]
        elif isinstance(item.get("parts"), list):
            texts = [
                p.get("text", "")
                for p in item["parts"]
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            ]
            text = "\n".join(t for t in texts if t)
        text = text.strip()
        if not text or text.startswith("System Instruction:"):
            continue
        normalized.append({"role": "model" if role in ("model", "assistant") else "user", "text": text})
    return normalized


# --- CATALOGUE DE PARCOURS EXISTANTS (.GPX) : voir catalog.py ---


class GpxImportRequest(BaseModel):
    """Import d'un fichier GPX local pour l'afficher sur la carte interactive."""
    gpx_xml: str
    filename: Optional[str] = "parcours_importe.gpx"


# --- ENDPOINTS ROUTAGE & GPX ---
@app.get("/routes")
async def list_catalog_routes():
    """Retourne tous les parcours existants (.gpx) à afficher et sélectionner sur la carte."""
    routes = load_catalog_routes()
    return {"count": len(routes), "routes": routes}


@app.post("/routes/parse-gpx")
async def parse_uploaded_gpx(request: GpxImportRequest):
    """Parse un fichier .gpx importé par l'utilisateur pour l'afficher sur la carte."""
    try:
        stem = Path(request.filename or "import").stem
        return parse_gpx_to_route_obj(request.gpx_xml, f"import-{stem}", fallback_name=stem)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Fichier GPX invalide : {str(e)}")


@app.post("/route/generate")
async def generate_route_endpoint(request: RouteGenerateRequest):
    """Génère un parcours réel (ORS ou fallback) + profil altimétrique + GPX."""
    try:
        return generate_route_data(
            start_lat=request.start_lat,
            start_lon=request.start_lon,
            distance_km=request.distance_km,
            terrain=request.terrain,
            route_type=request.route_type,
            seed=request.seed,
            waypoints=request.waypoints,
            name=request.name,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération du parcours : {str(e)}")


@app.post("/route/candidates")
async def route_candidates_endpoint(request: RouteCandidatesRequest):
    """
    Génère N parcours candidats (départ utilisateur + zones de départ OSM proches, plusieurs variantes),
    calcule leurs features et les renvoie triés par score (heuristique, en attendant le modèle de ranking).
    """
    prefs = {
        "distance_km": request.distance_km,
        "terrain": request.terrain,
        "ambiance": request.ambiance,
        "dplus_max": request.dplus_max,
        "max_start_km": request.max_start_km,
    }
    try:
        candidates = generate_candidates(
            request.start_lat, request.start_lon, prefs, n=max(1, min(request.n, 12)),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération des candidats : {str(e)}")
    if not request.include_gpx:
        for c in candidates:
            c.pop("gpx_xml", None)
    return {"prefs": prefs, "count": len(candidates), "candidates": candidates}


@app.post("/route/gpx")
async def export_gpx_endpoint(request: GpxExportRequest):
    """Exporte une liste de coordonnées [lon, lat, ele] en fichier .gpx téléchargeable."""
    if len(request.coordinates) < 2:
        raise HTTPException(status_code=400, detail="Au moins 2 points GPS sont requis.")
    gpx_xml = build_gpx_xml(request.name, request.coordinates)
    safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", request.name).strip("_") or "parcours_amici"
    return Response(
        content=gpx_xml,
        media_type="application/gpx+xml",
        headers={"Content-Disposition": f'attachment; filename="{safe_filename}.gpx"'},
    )


# --- ENDPOINT PRINCIPAL CHAT GATEWAY ---
@app.post("/chat")
async def chat_gateway(request: ChatRequest):
    """
    Point d'entrée principal (Gateway AMICI).
    Route vers Gemini, Ollama ou DistilBERT, et pilote la carte + génération GPX si pertinent.
    """
    model_type = request.model or "gemini-text"
    user_msg = (request.message or "").strip()

    print(f"[AMICI] Incoming -> Model: {model_type} | Msg: {user_msg[:60]}...")

    # 1. Pilotage IA de la carte : analyse d'un parcours déjà sélectionné OU génération d'un nouveau parcours
    generated_route: Optional[Dict[str, Any]] = None
    msg_lower = user_msg.lower()
    analyzing_selected = bool(
        request.current_route
        and any(
            kw in msg_lower
            for kw in (
                "ce parcours", "parcours sélectionné", "parcours selectionne",
                "matériel pour", "materiel pour", "analyse ce", "conseille-moi pour",
            )
        )
        and not any(kw in msg_lower for kw in ("crée", "cree", "génère", "genere", "nouvelle boucle", "autre variante", "raccourci", "allonge"))
    )

    if not analyzing_selected:
        route_intent = _detect_route_intent(user_msg, model_type, request.current_route)
        if route_intent:
            start_lat = request.location.lat if request.location else 45.7772
            start_lon = request.location.lon if request.location else 4.855
            route_type = "waypoints" if (request.waypoints and len(request.waypoints) > 0) else "loop"
            generated_route = generate_route_data(
                start_lat=start_lat,
                start_lon=start_lon,
                distance_km=route_intent["distance_km"],
                terrain=route_intent["terrain"],
                route_type=route_type,
                seed=route_intent["seed"],
                waypoints=request.waypoints,
                name=route_intent.get("name"),
            )

    active_route_for_context = generated_route or (request.current_route if analyzing_selected else None)
    route_context_block = ""
    if active_route_for_context:
        st = active_route_for_context.get("stats", {})
        header_tag = (
            "[PARCOURS GÉNÉRÉ ET AFFICHÉ SUR LA CARTE INTERACTIVE]"
            if generated_route
            else "[PARCOURS EXISTANT SÉLECTIONNÉ SUR LA CARTE INTERACTIVE]"
        )
        route_context_block = (
            f"\n\n{header_tag}\n"
            f"- Nom : {active_route_for_context.get('name', 'Parcours')}\n"
            f"- Terrain : {active_route_for_context.get('terrain', 'trail')}\n"
            f"- Distance : {st.get('distance_km', 0)} km\n"
            f"- Dénivelé positif (D+) : +{st.get('elevation_gain_m', 0)} m\n"
            f"- Dénivelé négatif (D-) : -{st.get('elevation_loss_m', 0)} m\n"
            f"- Altitude min / max : {st.get('elevation_min_m', 0)} m / {st.get('elevation_max_m', 0)} m\n"
            "Consigne : appuie-toi sur ces chiffres exacts pour recommander l'allure/gestion d'effort "
            "et le matériel adapté (chaussures, textile, hydratation, sécurité)."
        )

    enriched_user_msg = f"{user_msg}{route_context_block}".strip()
    history_items = _extract_history_messages(request.history)
    if history_items and history_items[-1]["role"] == "user" and history_items[-1]["text"] == user_msg:
        history_items = history_items[:-1]

    # --- CAS 1 : ANALYSEUR DE SENTIMENT (DistilBERT) ---
    if model_type == "sentiment-analyzer":
        if classifier:
            res = classifier(user_msg)
            label = res[0]["label"]
            score = round(res[0]["score"] * 100, 2)
            return {"response": f"Analyse Sentiment : {label} (Confiance : {score}%)"}
        return {"response": "Modèle de sentiment non chargé."}

    # --- CAS 2 : OLLAMA (Local Docker) ---
    if "local" in model_type or "mistral" in model_type or "ollama" in model_type:
        system_prompt = (
            "Tu es AMICI, un assistant IA polyvalent et expert en création de parcours de course/trail et conseil matériel. "
            "Réponds en français de manière structurée et concise."
        )
        if request.system_instruction:
            system_prompt += f"\n\nConsignes supplémentaires : {request.system_instruction}"
        try:
            messages = [{"role": "system", "content": system_prompt}]
            for h in history_items[-10:]:
                messages.append({
                    "role": "assistant" if h["role"] == "model" else "user",
                    "content": h["text"],
                })
            messages.append({"role": "user", "content": enriched_user_msg})

            res = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
                timeout=120,
            )
            if res.status_code == 200:
                data = res.json()
                reply = data.get("message", {}).get("content") or data.get("response", "")
                return {"response": reply.strip(), "route": generated_route}
            return {
                "response": f"Erreur Ollama (HTTP {res.status_code})."
                + (
                    f"\n\nLe parcours **{generated_route['name']}** ({generated_route['stats']['distance_km']} km, +{generated_route['stats']['elevation_gain_m']} m D+) a tout de même été tracé sur la carte !"
                    if generated_route
                    else ""
                ),
                "route": generated_route,
            }
        except Exception as e:
            if generated_route:
                st = generated_route["stats"]
                return {
                    "response": (
                        f"J'ai tracé votre parcours **{generated_route['name']}** sur la carte interactive "
                        f"(**{st['distance_km']} km**, **+{st['elevation_gain_m']} m D+**, **-{st['elevation_loss_m']} m D-**).\n\n"
                        f"*(Service Ollama indisponible : {str(e)} — vous pouvez tout de même explorer la carte et télécharger le fichier `.gpx` !)*"
                    ),
                    "route": generated_route,
                }
            return {"response": f"Erreur de connexion au service local Ollama : {str(e)}"}

    # --- CAS 3 : GEMINI (Google) ---
    if not GOOGLE_API_KEY:
        if active_route_for_context:
            st = active_route_for_context.get("stats", {})
            terrain_r = active_route_for_context.get("terrain", "route")
            dist_r = float(st.get("distance_km", 0) or 0)
            dplus_r = int(st.get("elevation_gain_m", 0) or 0)
            shoes_tip = (
                "Chaussures **trail** à crampons polyvalents (3,5–5 mm) et bon maintien cheville"
                if terrain_r == "trail" or dplus_r >= 250
                else "Chaussures **route** confortables avec amorti adapté à la distance"
            )
            hydro_tip = (
                "Gilet d'hydratation (2 × 500 ml + coupe-vent léger + ravitaillement énergétique)"
                if dist_r >= 12 or dplus_r >= 350
                else "Flasque 250–500 ml ou ceinture légère selon la température"
            )
            return {
                "response": (
                    f"### {active_route_for_context.get('name', 'Parcours sélectionné')}\n\n"
                    f"- **Distance** : {dist_r} km\n"
                    f"- **Dénivelé** : +{dplus_r} m D+ / -{st.get('elevation_loss_m', 0)} m D-\n"
                    f"- **Altitude** : {st.get('elevation_min_m', 0)} m à {st.get('elevation_max_m', 0)} m\n\n"
                    f"### Matériel recommandé\n"
                    f"- **Chaussures** : {shoes_tip}\n"
                    f"- **Hydratation & portage** : {hydro_tip}\n"
                    f"- **Sécurité** : téléphone chargé avec la trace `.gpx`, veste adaptée à la météo.\n\n"
                    f"*(Ajoutez `GOOGLE_API_KEY` dans `.env` pour activer les conseils complets personnalisés par Gemini.)*"
                ),
                "route": generated_route,
            }
        raise HTTPException(
            status_code=500,
            detail="Clé API Google (GOOGLE_API_KEY) manquante dans l'environnement.",
        )

    try:
        system_instruction = "Tu es AMICI, un assistant intelligent, clair et structuré en français."
        if model_type == "gemini-code":
            system_instruction = "Tu es un expert en programmation. Tu réponds avec du code propre, optimisé et commenté."
        elif model_type == "gemini-analytics":
            system_instruction = "Tu es un Data Analyst expert. Tu cherches des tendances, des anomalies et tu structures tes réponses avec des listes claires."
        elif model_type == "gemini-vision":
            system_instruction = "Décris précisément ce que tu vois ou analyse cette image."
        elif model_type == "amici-parcours" or generated_route is not None:
            system_instruction = (
                "Tu es AMICI Parcours, un coach expert en course à pied, trail, itinéraires et matériel. "
                "Appuie-toi sur les données réelles du parcours affiché sur la carte (distance, D+, D-, terrain) "
                "pour conseiller l'allure, les points de vigilance et le matériel adapté (chaussures, textile, hydratation). "
                "Structure tes réponses en Markdown clair et concis."
            )

        if request.system_instruction:
            system_instruction = f"{system_instruction}\n\nConsignes personnalisées : {request.system_instruction}"

        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=system_instruction,
        )

        contents: List[Dict[str, Any]] = []
        for h in history_items[-14:]:
            contents.append({"role": h["role"], "parts": [h["text"]]})

        current_parts: List[Any] = []
        if request.file and request.file.data and (request.file.isImage or request.file.mime_type.startswith("image/")):
            current_parts.append({
                "mime_type": request.file.mime_type,
                "data": request.file.data,
            })
        current_parts.append(enriched_user_msg)
        contents.append({"role": "user", "parts": current_parts})

        response = model.generate_content(contents)
        return {
            "response": (response.text or "").strip(),
            "route": generated_route,
        }

    except Exception as e:
        print(f"[AMICI] Erreur Gemini: {e}")
        if generated_route:
            st = generated_route["stats"]
            return {
                "response": (
                    f"Le parcours **{generated_route['name']}** (**{st['distance_km']} km**, **+{st['elevation_gain_m']} m D+**) "
                    f"a été généré sur la carte et le fichier `.gpx` est prêt.\n\n"
                    f"*(Erreur Gemini lors du commentaire : {str(e)})*"
                ),
                "route": generated_route,
            }
        raise HTTPException(status_code=500, detail=str(e))


# --- ENDPOINT LEGACY SENTIMENT ---
@app.post("/analyse")
def analyze_sentiment_legacy(request: Dict[str, Any]):
    if classifier is None:
        return {"error": "Le modèle DistilBERT n'est pas disponible."}
    text = request.get("text") or request.get("message") or ""
    if not text:
        raise HTTPException(status_code=400, detail="Texte manquant.")
    result = classifier(text)
    return result[0]


@app.get("/")
def read_root():
    return {
        "status": "AMICI AI Gateway & Route Engine en ligne 🚀",
        "version": "3.0.0",
        "gemini_configured": bool(GOOGLE_API_KEY),
        "ors_configured": bool(ORS_API_KEY),
        "routing_engine": "openrouteservice" if ORS_API_KEY else "osrm-fallback / demo",
    }
