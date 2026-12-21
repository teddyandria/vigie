"""Lance l'agent sur les 20 alertes simulées par simulate.py et compte les bons diagnostics.

Chaque enquête est évaluée par evaluer_jour d'eval.py, comme les 5 pannes du projet.
Les résultats sont écrits dans data/simulation/eval.json.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from langfuse import get_client

from eval import evaluer_jour

DOSSIER = Path("data/simulation")

# Une enquête attend surtout les réponses d'OpenAI : en lancer 5 à la fois divise la durée par 5.
ENQUETES_EN_PARALLELE = 5


def lire_json(nom):
    with open(DOSSIER / nom, encoding="utf-8") as f:
        return json.load(f)


def main():
    alertes = lire_json("alerts.json")
    incidents = lire_json("incidents.json")
    descriptions = lire_json("scenarios.json")
    session_id = f"simulation-{datetime.now():%Y%m%d-%H%M%S}"

    def enqueter(jour):
        return evaluer_jour(jour, alertes[jour], incidents[jour], session_id)

    jours = sorted(alertes)
    print(f"{len(jours)} enquêtes, {ENQUETES_EN_PARALLELE} à la fois...")
    try:
        with ThreadPoolExecutor(ENQUETES_EN_PARALLELE) as pool:
            resultats = list(pool.map(enqueter, jours))
    finally:
        get_client().flush()

    for resultat in resultats:
        resultat["scenario"] = descriptions[resultat["jour"]]
        resultat["tout_ok"] = resultat["cause_ok"] and resultat["variables_ok"] and resultat["action_ok"]
        statut = "OK" if resultat["tout_ok"] else "KO"
        print(f"{statut} {resultat['jour']} attendu={resultat.get('cause_attendue')} "
              f"obtenu={resultat.get('cause_obtenue', 'ERREUR')} action={resultat.get('action_obtenue')}")

    scores = {
        "nb_enquetes": len(resultats),
        "cause_ok": sum(r["cause_ok"] for r in resultats),
        "variables_ok": sum(r["variables_ok"] for r in resultats),
        "action_ok": sum(r["action_ok"] for r in resultats),
        "tout_ok": sum(r["tout_ok"] for r in resultats),
        "erreurs": sum("erreur" in r for r in resultats),
        "cout_total_usd": round(sum(r.get("cout_usd") or 0 for r in resultats), 3),
        "duree_moyenne_s": round(sum(r["duree_s"] for r in resultats) / len(resultats), 1),
    }
    print(json.dumps(scores, indent=2))

    with open(DOSSIER / "eval.json", "w", encoding="utf-8") as f:
        json.dump({"session": session_id, "scores": scores, "enquetes": resultats}, f, indent=4, ensure_ascii=False)
    print(f"Résultats : {DOSSIER / 'eval.json'} (session Langfuse : {session_id})")


if __name__ == "__main__":
    main()
