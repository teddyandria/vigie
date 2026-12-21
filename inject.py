"""Injecte une panne connue dans les lots 03 à 07 et écrit la vérité dans data/incidents.json.

Les lots 01, 02 et 08 restent sains. Les lots sont tirés avec la même graine que make_data.py,
donc les lots sains ne changent pas.
"""

import json

import numpy as np
import pandas as pd


def bug_unite(lot, rng):
    """Montants en centimes au lieu d'euros."""
    lot["credit_amount"] = lot["credit_amount"] * 100
    return lot


def donnees_manquantes(lot, rng):
    """40 % des durées vides."""
    lignes = lot.sample(frac=0.4, random_state=rng).index
    lot.loc[lignes, "duration"] = np.nan
    return lot


def modalite_inconnue(lot, rng):
    """30 % des motifs remplacés par une valeur jamais vue."""
    lignes = lot.sample(frac=0.3, random_state=rng).index
    lot.loc[lignes, "purpose"] = "new_value_panne"
    return lot


def derive_population(lot, rng):
    """Clients plus âgés de 8 ans, donc avec plus d'ancienneté dans leur emploi."""
    lot["age"] = lot["age"] + 8
    lot["employment"] = lot["employment"].replace({"<1": ">=7", "1<=X<4": ">=7", "4<=X<7": ">=7"})
    return lot


def fausse_alerte(lot, rng):
    """80 % de num_dependents passés à 2 : la variable change, mais compte très peu pour le modèle."""
    lignes = lot.sample(frac=0.8, random_state=rng).index
    lot.loc[lignes, "num_dependents"] = 2
    return lot


# Pour chaque lot en panne : la panne, puis la vérité attendue de l'agent.
INCIDENTS = {
    "day_03": (bug_unite, ["credit_amount"], "corriger_pipeline"),
    "day_04": (donnees_manquantes, ["duration"], "corriger_pipeline"),
    "day_05": (modalite_inconnue, ["purpose"], "corriger_pipeline"),
    "day_06": (derive_population, ["age", "employment"], "reentrainer_model"),
    "day_07": (fausse_alerte, ["num_dependents"], "ignorer"),
}


def main():
    production = pd.read_csv("data/production.csv")
    rng_lots = np.random.default_rng(seed=42)    # même graine que make_data.py
    rng_pannes = np.random.default_rng(seed=43)  # choisit les lignes touchées par une panne

    verite = {}
    for i in range(1, 9):
        day = f"day_{i:02d}"
        # On tire chaque lot, même sain, pour garder la même suite de tirages que make_data.py.
        lot = production.sample(n=250, random_state=rng_lots, replace=True).reset_index(drop=True)
        if day not in INCIDENTS:
            continue

        panne, variables, action = INCIDENTS[day]
        lot = panne(lot, rng_pannes)
        lot.to_csv(f"data/batches/{day}.csv", index=False)
        verite[day] = {"cause": panne.__name__, "variables": variables, "action": action}

    with open("data/incidents.json", "w", encoding="utf-8") as f:
        json.dump(verite, f, indent=4)


if __name__ == "__main__":
    main()
