"""Télécharge credit-g, le coupe en référence et réserve de production, puis tire 8 lots quotidiens."""

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml


def main():
    credit = fetch_openml(name="credit-g", version=1, as_frame=True, parser="pandas")

    # On mélange les 1000 lignes : 600 pour la référence (l'entraînement), 400 pour la production.
    melange = credit.frame.sample(n=1000, random_state=42)
    reference = melange.iloc[:600].reset_index(drop=True)
    production = melange.iloc[600:]
    reference.to_csv("data/reference.csv", index=False)
    production.to_csv("data/production.csv", index=False)

    # 8 lots de 250 lignes tirés avec remise : chacun est un peu différent, comme de vraies journées.
    Path("data/batches").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=42)
    for i in range(1, 9):
        lot = production.sample(n=250, random_state=rng, replace=True)
        lot.to_csv(f"data/batches/day_{i:02d}.csv", index=False)


if __name__ == "__main__":
    main()
