"""Les 6 outils de l'agent.

Chaque outil prend un lot (et parfois une variable) et renvoie un petit dictionnaire.
@tool transforme la fonction en outil : le LLM lit son nom, ses paramètres et sa docstring
pour savoir quand l'appeler. Les docstrings sont donc des instructions pour l'agent.
"""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from psi import construire_bacs, psi_lot


# lru_cache garde le résultat en mémoire : chaque fichier n'est lu qu'une fois.
@lru_cache
def _load_data():
    reference = pd.read_csv("data/reference.csv")
    return reference, construire_bacs(reference)


@lru_cache
def _load_lot(day):
    """Lit un lot du projet (data/batches) ou un lot simulé (data/simulation/batches). None s'il n'existe pas."""
    for dossier in ["data/batches", "data/simulation/batches"]:
        chemin = Path(dossier) / f"{day}.csv"
        if chemin.exists():
            return pd.read_csv(chemin)
    return None


def _arrondi(valeur) -> float | None:
    """Arrondit à 3 décimales. None pour une valeur absente (NaN)."""
    if valeur is None or pd.isna(valeur):
        return None
    return round(float(valeur), 3)


def _erreur_jour(day):
    return {"erreur": f"jour inconnu : {day}, format attendu : day_01 à day_08"}


@tool
def compute_psi(day: str) -> dict:
    """Calcule le PSI de chaque variable, référence contre lot.
    Si le psi vaut moins de 0,1, c'est considéré comme normal. De 0,1 à 0,25, il faut surveiller la variable en question, supérieur à 0,25, il y a un changement fort.
    Un PSI élevé indique qu'une variable a changé, pas pourquoi ni si elle compte pour le modèle.

    À utiliser en premier lieu, après une alerte, pour savoir quelles variables examiner avec les autres outils.

    Args:
        day: nom du lot, au format "day_03".
    """
    _, bacs = _load_data()
    lot = _load_lot(day)
    if lot is None:
        return _erreur_jour(day)

    psi = psi_lot(bacs, lot)
    return {
        "jour": day,
        "psi": {variable: round(valeur, 3) for variable, valeur in psi.items()},
    }


@tool
def compare_mean_median(day: str, variable: str) -> dict:
    """Compare la moyenne et la médiane d'une variable entre la référence et le lot du jour. 
    Si seule la moyenne bouge, quelques valeurs extrêmes en sont la cause. Si la moyenne et la médiane bougent ensemble, c'est toute la distribution qui est décalée.
    À utiliser après le PSI, pour mesurer l'ampleur d'un écart sur une variable signalée.
    Un rapport proche de 100, 1000 ou 0,01 suggère un problème d'unité (centimes au lieu d'euros, par exemple)
    
    Args:
        day: nom du lot, au format "day_03".
        variable: nom d'une variable numérique, par exemple "credit_amount" ou "age". Pour une variable texte, utiliser l'outil : never_seen_modality.
    """
    reference, _ = _load_data()
    lot = _load_lot(day)
    if lot is None:
        return _erreur_jour(day)
    if variable not in reference.columns:
        return {"erreur": f"variable inconnue : {variable}."}
    if not pd.api.types.is_numeric_dtype(reference[variable]):
        return {"erreur": "le format de variable n'est pas accepté.Format attendu : numerique."}

    mean_ref = reference[variable].mean()
    mean_lot = lot[variable].mean()
    median_ref = reference[variable].median()
    median_lot = lot[variable].median()

    # Pas de rapport si la référence vaut 0 (division impossible).
    rapport_median = median_lot / median_ref if median_ref else None
    rapport_mean = mean_lot / mean_ref if mean_ref else None

    return {
        "jour": day,
        "variable": variable,
        "reference": {"moyenne": _arrondi(mean_ref), "mediane": _arrondi(median_ref)},
        "lot": {"moyenne": _arrondi(mean_lot), "mediane": _arrondi(median_lot)},
        "rapport": {"moyenne": _arrondi(rapport_mean), "mediane": _arrondi(rapport_median)},
    }


@tool
def missing_data_rate(day: str) -> dict:
    """Calcule le taux de valeurs manquantes de chaque variable du lot, comparé à la référence.

    À utiliser quand une variable a un PSI élevé mais que sa moyenne et sa médiane ont peu bougé : le changement vient peut-être de cases vides.

    Ne renvoie que les variables qui ont au moins une valeur manquante dans le lot. Un taux de 0.4 signifie 40 % de cases vides. La référence n'a normalement aucune valeur manquante : un taux élevé et soudain indique en général un problème de collecte ou de pipeline, pas un vrai changement chez les clients. Si "taux" est vide, le lot est complet.

    Args:
        day: nom du lot, au format "day_03".
    """
    reference, _ = _load_data()
    lot = _load_lot(day)
    if lot is None:
        return _erreur_jour(day)

    # isna() vaut True pour une case vide : sa moyenne par colonne est la part de cases vides.
    taux_lot = lot.isna().mean()
    taux_ref = reference.isna().mean()

    taux = {}
    for variable, t in taux_lot.items():
        if t > 0:
            taux[variable] = {
                "lot": round(float(t), 3),
                "reference": round(float(taux_ref.get(variable, 0.0)), 3),
            }

    return {"jour": day, "taux": taux}


@tool
def never_seen_modality(day: str) -> dict:
    """Cherche, dans les variables texte du lot, les valeurs qui n'existent pas dans la référence.

    À utiliser quand une variable texte (par exemple "purpose") a un PSI élevé, pour savoir si c'est parce qu'une valeur inconnue est apparue.
    Le modèle n'a jamais appris ces valeurs : il prédit à l'aveugle pour les clients concernés. Une valeur inconnue qui touche beaucoup de lignes d'un coup indique en général un problème technique (nouveau choix dans l'application, faute de frappe, encodage changé), pas un
    vrai changement chez les clients.

    Ne renvoie que les variables qui ont au moins une valeur inconnue, avec le nombre de lignes par valeur et la part du lot touchée (0.3 = 30 %).
    Si "modalites_inconnues" est vide, toutes les valeurs sont connues.
    Les cases vides ne sont pas comptées : voir missing_data_rate.

    Args:
        day: nom du lot, au format "day_03".
    """
    reference, _ = _load_data()
    lot = _load_lot(day)
    if lot is None:
        return _erreur_jour(day)

    resultat = {}
    for colonne in reference.columns:
        if not pd.api.types.is_string_dtype(reference[colonne]):
            continue

        valeurs_lot = lot[colonne].dropna()  # une case vide n'est pas une valeur inconnue
        inconnues = valeurs_lot[~valeurs_lot.isin(reference[colonne])]
        if inconnues.empty:
            continue

        resultat[colonne] = {
            "valeurs": {valeur: int(n) for valeur, n in inconnues.value_counts().items()},
            "part_du_lot": round(len(inconnues) / len(lot), 3),
        }

    return {"jour": day, "modalites_inconnues": resultat}


@lru_cache
def _load_importances():
    """Importances calculées par train.py. None si le fichier n'existe pas encore."""
    chemin = Path("data/importances.json")
    if not chemin.exists():
        return None
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


@tool
def feature_importance(variable: str) -> dict:
    """Indique à quel point le modèle s'appuie sur une variable pour prédire.

    À utiliser après avoir trouvé une variable qui a beaucoup changé, pour
    juger si ce changement peut dégrader les prédictions. Une variable qui
    dérive mais compte peu pour le modèle est souvent une fausse alerte.
    Attention : une faible importance ne rend pas acceptable un problème
    technique (unité fausse, valeurs manquantes, modalité inconnue), qu'il
    faut corriger dans tous les cas.

    Renvoie :
    - importance : perte de qualité du modèle (AUC) quand on brouille la
      variable. 0 ou négatif = la variable ne sert pas.
    - rang : 1 = la variable la plus importante du modèle.
    - part : part de l'importance totale du modèle (0.5 = 50 %).
    - niveau : "forte" (part >= 10 %), "moyenne" (>= 3 %) ou "faible".

    Args:
        variable: nom d'une variable du modèle, par exemple "credit_amount".
    """
    importances = _load_importances()
    if importances is None:
        return {"erreur": "importances introuvables : lancer d'abord python train.py"}
    if variable not in importances:
        return {"erreur": f"variable inconnue : {variable}. Variables disponibles : {list(importances)}"}

    # Les importances négatives sont du bruit : on les compte comme 0.
    positives = {nom: max(valeur, 0.0) for nom, valeur in importances.items()}
    total = sum(positives.values())

    # importances.json est trié de la plus importante à la moins importante : la position donne le rang.
    rang = list(importances).index(variable) + 1
    part = positives[variable] / total if total > 0 else 0.0

    if part >= 0.10:
        niveau = "forte"
    elif part >= 0.03:
        niveau = "moyenne"
    else:
        niveau = "faible"

    return {
        "variable": variable,
        "importance": round(float(importances[variable]), 4),
        "rang": rang,
        "nb_variables": len(importances),
        "part": round(part, 3),
        "niveau": niveau,
    }


@tool
def get_runbook() -> dict:
    """Renvoie la procédure d'astreinte de l'équipe (RUNBOOK.md) pour enquêter sur une alerte de dérive.

    À appeler en premier, au début de chaque enquête, avant tout autre outil.
    Le runbook indique dans quel ordre utiliser les outils, comment
    reconnaître chacune des cinq causes possibles (bug_unite,
    donnees_manquantes, modalite_inconnue, derive_population,
    fausse_alerte) et quelle action recommander (corriger_pipeline,
    reentrainer_model, ignorer). Suivre cette procédure plutôt
    qu'improviser, et reprendre ses mots-clés à l'identique dans la
    conclusion.
    """
    chemin = Path("RUNBOOK.md")
    if not chemin.exists():
        return {"erreur": f"Le fichier : {chemin} n'existe pas."}
    return {"runbook": chemin.read_text(encoding="utf-8")}


TOOLS = [compute_psi, compare_mean_median, missing_data_rate, never_seen_modality, feature_importance, get_runbook]