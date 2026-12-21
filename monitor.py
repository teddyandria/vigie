"""Calcule le PSI de chaque variable des 8 lots et écrit dans data/alerts.json celles qui dépassent le seuil."""

import json

import pandas as pd

from psi import construire_bacs, psi_lot

SEUIL_PSI = 0.25


def main():
    bacs = construire_bacs(pd.read_csv("data/reference.csv"))

    alertes = {}
    for i in range(1, 9):
        day = f"day_{i:02d}"
        psi = psi_lot(bacs, pd.read_csv(f"data/batches/{day}.csv"))
        derives = {variable: round(valeur, 3) for variable, valeur in psi.items() if valeur > SEUIL_PSI}
        if derives:
            alertes[day] = derives

    with open("data/alerts.json", "w", encoding="utf-8") as f:
        json.dump(alertes, f, indent=4)


# Ce bloc ne s'exécute que si on lance "python monitor.py", pas quand un autre fichier importe SEUIL_PSI.
if __name__ == "__main__":
    main()
