"""Fabrique 20 alertes simulées, 4 par cause, pour évaluer l'agent sur plus de cas.

Pour chaque scénario : on tire un lot sain, on y injecte une panne connue, puis on écrit
dans data/simulation/ le lot (batches/sim_XX.csv), la vérité (incidents.json),
les alertes PSI (alerts.json) et la description du scénario (scenarios.json).

Les scénarios marqués PIÈGE touchent une variable qui compte peu pour le modèle :
la panne est technique, il faut quand même corriger.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from monitor import SEUIL_PSI
from psi import construire_bacs, psi_lot

DOSSIER = Path("data/simulation")
TAILLE_LOT = 250

ACTIONS = {
    "bug_unite": "corriger_pipeline",
    "donnees_manquantes": "corriger_pipeline",
    "modalite_inconnue": "corriger_pipeline",
    "derive_population": "reentrainer_model",
    "fausse_alerte": "ignorer",
}

SCENARIOS = [
    # bug_unite
    {"description": "credit_amount × 1000", "cause": "bug_unite",
     "pannes": [{"type": "multiplier", "variable": "credit_amount", "facteur": 1000}]},
    {"description": "credit_amount ÷ 100", "cause": "bug_unite",
     "pannes": [{"type": "multiplier", "variable": "credit_amount", "facteur": 0.01}]},
    {"description": "duration × 10", "cause": "bug_unite",
     "pannes": [{"type": "multiplier", "variable": "duration", "facteur": 10}]},
    {"description": "PIÈGE : residence_since × 10", "cause": "bug_unite",
     "pannes": [{"type": "multiplier", "variable": "residence_since", "facteur": 10}]},

    # donnees_manquantes
    {"description": "25 % de age vide", "cause": "donnees_manquantes",
     "pannes": [{"type": "vider", "variable": "age", "part": 0.25}]},
    {"description": "50 % de checking_status vide", "cause": "donnees_manquantes",
     "pannes": [{"type": "vider", "variable": "checking_status", "part": 0.5}]},
    {"description": "15 % de credit_amount vide", "cause": "donnees_manquantes",
     "pannes": [{"type": "vider", "variable": "credit_amount", "part": 0.15}]},
    {"description": "PIÈGE : 60 % de own_telephone vide", "cause": "donnees_manquantes",
     "pannes": [{"type": "vider", "variable": "own_telephone", "part": 0.6}]},

    # modalite_inconnue
    {"description": "faute de frappe 'skiled' sur 60 % des job 'skilled'", "cause": "modalite_inconnue",
     "pannes": [{"type": "remplacer", "variable": "job", "part": 0.6, "ancienne": "skilled", "nouvelle": "skiled"}]},
    {"description": "encodage 'radio_tv' au lieu de 'radio/tv' dans purpose", "cause": "modalite_inconnue",
     "pannes": [{"type": "remplacer", "variable": "purpose", "part": 1.0, "ancienne": "radio/tv", "nouvelle": "radio_tv"}]},
    {"description": "valeur 'crypto' sur 20 % de checking_status", "cause": "modalite_inconnue",
     "pannes": [{"type": "remplacer", "variable": "checking_status", "part": 0.2, "ancienne": None, "nouvelle": "crypto"}]},
    {"description": "PIÈGE : 'OWN' au lieu de 'own' dans housing", "cause": "modalite_inconnue",
     "pannes": [{"type": "remplacer", "variable": "housing", "part": 1.0, "ancienne": "own", "nouvelle": "OWN"}]},

    # derive_population
    {"description": "70 % des clients passent à checking_status '<0'", "cause": "derive_population",
     "pannes": [{"type": "basculer", "variable": "checking_status", "part": 0.7, "valeur": "<0"}]},
    {"description": "duration + 12 mois", "cause": "derive_population",
     "pannes": [{"type": "ajouter", "variable": "duration", "valeur": 12}]},
    {"description": "70 % passent à credit_history 'critical/other existing credit'", "cause": "derive_population",
     "pannes": [{"type": "basculer", "variable": "credit_history", "part": 0.7, "valeur": "critical/other existing credit"}]},
    {"description": "savings_status '>=1000' pour 70 % et credit_amount × 1,6", "cause": "derive_population",
     "pannes": [{"type": "basculer", "variable": "savings_status", "part": 0.7, "valeur": ">=1000"},
                {"type": "multiplier", "variable": "credit_amount", "facteur": 1.6}]},

    # fausse_alerte
    {"description": "90 % des clients ont un téléphone", "cause": "fausse_alerte",
     "pannes": [{"type": "basculer", "variable": "own_telephone", "part": 0.9, "valeur": "yes"}]},
    {"description": "70 % des clients passent locataires", "cause": "fausse_alerte",
     "pannes": [{"type": "basculer", "variable": "housing", "part": 0.7, "valeur": "rent"}]},
    {"description": "80 % passent à residence_since 1", "cause": "fausse_alerte",
     "pannes": [{"type": "basculer", "variable": "residence_since", "part": 0.8, "valeur": 1}]},
    {"description": "70 % passent à property_magnitude 'no known property'", "cause": "fausse_alerte",
     "pannes": [{"type": "basculer", "variable": "property_magnitude", "part": 0.7, "valeur": "no known property"}]},
]


def appliquer_panne(lot, panne, rng):
    """Modifie le lot selon une panne. rng sert à choisir les lignes touchées."""
    variable = panne["variable"]

    if panne["type"] == "multiplier":
        lot[variable] = lot[variable] * panne["facteur"]

    elif panne["type"] == "ajouter":
        lot[variable] = lot[variable] + panne["valeur"]

    elif panne["type"] == "vider":
        lignes = lot.sample(frac=panne["part"], random_state=rng).index
        lot.loc[lignes, variable] = np.nan

    elif panne["type"] == "remplacer":
        # Une valeur jamais vue remplace une part des lignes,
        # ou seulement des lignes qui valent "ancienne" si elle est donnée.
        candidates = lot if panne["ancienne"] is None else lot[lot[variable] == panne["ancienne"]]
        lignes = candidates.sample(frac=panne["part"], random_state=rng).index
        lot.loc[lignes, variable] = panne["nouvelle"]

    elif panne["type"] == "basculer":
        # Une part des clients passe vers une valeur déjà connue : un vrai changement.
        candidates = lot[lot[variable] != panne["valeur"]]
        lignes = candidates.sample(frac=panne["part"], random_state=rng).index
        lot.loc[lignes, variable] = panne["valeur"]

    return lot


def tirer_lot_sain(production, bacs, rng):
    """Tire un lot sans aucune alerte, pour que seule la panne injectée en déclenche une."""
    while True:
        lot = production.sample(n=TAILLE_LOT, random_state=rng, replace=True).reset_index(drop=True)
        if max(psi_lot(bacs, lot).values()) <= SEUIL_PSI:
            return lot


def ecrire_json(nom, contenu):
    with open(DOSSIER / nom, "w", encoding="utf-8") as f:
        json.dump(contenu, f, indent=4, ensure_ascii=False)


def main():
    reference = pd.read_csv("data/reference.csv")
    production = pd.read_csv("data/production.csv")
    bacs = construire_bacs(reference)
    rng = np.random.default_rng(seed=2026)

    (DOSSIER / "batches").mkdir(parents=True, exist_ok=True)
    incidents = {}
    alertes = {}
    descriptions = {}

    for numero, scenario in enumerate(SCENARIOS, start=1):
        nom = f"sim_{numero:02d}"

        lot = tirer_lot_sain(production, bacs, rng)
        for panne in scenario["pannes"]:
            lot = appliquer_panne(lot, panne, rng)
        lot.to_csv(DOSSIER / "batches" / f"{nom}.csv", index=False)

        variables = [panne["variable"] for panne in scenario["pannes"]]
        psi = psi_lot(bacs, lot)
        derives = {variable: round(valeur, 3) for variable, valeur in psi.items() if valeur > SEUIL_PSI}

        incidents[nom] = {"cause": scenario["cause"], "variables": variables, "action": ACTIONS[scenario["cause"]]}
        alertes[nom] = derives
        descriptions[nom] = scenario["description"]

        # L'alerte doit porter exactement sur les variables modifiées, sinon la vérité serait fausse.
        if set(derives) != set(variables):
            print(f"ATTENTION {nom} : variables modifiées {variables}, variables en alerte {list(derives)}")
        print(f"{nom} {scenario['cause']:<20} {derives}")

    ecrire_json("incidents.json", incidents)
    ecrire_json("alerts.json", alertes)
    ecrire_json("scenarios.json", descriptions)


if __name__ == "__main__":
    main()
