"""Lance une enquête depuis le terminal : python investigate.py day_07"""

import argparse
import json

from langfuse import get_client
from langfuse.langchain import CallbackHandler

from agent import graph


def construire_message(day: str, alerte: dict) -> str:
    """Transforme une alerte de alerts.json en message pour l'agent.

    {"num_dependents": 1.839} devient "num_dependents (PSI 1.839)".
    Partagée avec eval.py, pour que l'évaluation envoie exactement le même message.
    """
    variables = ", ".join(f"{variable} (PSI {psi})" for variable, psi in alerte.items())
    return f"Alerte de dérive sur {day} : {variables}. Enquête et donne ton diagnostic."


def main():
    parser = argparse.ArgumentParser(description="Lance l'agent d'astreinte sur un lot et affiche son diagnostic.")
    parser.add_argument("day", help="le lot à investiguer, par exemple day_03")
    day = parser.parse_args().day

    with open("data/alerts.json", encoding="utf-8") as f:
        alertes = json.load(f)
    if day not in alertes:
        print(f"Aucune alerte pour : {day}")
        return

    message = construire_message(day, alertes[day])
    print(message)

    # CallbackHandler envoie chaque étape de l'enquête à Langfuse.
    resultat = graph.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"callbacks": [CallbackHandler()]},
    )

    print("\nEnquête :")
    for message in resultat["messages"]:
        for appel in getattr(message, "tool_calls", None) or []:
            print(f"  - {appel['name']}({appel['args']})")

    diagnostic = resultat["structured_response"]
    print("\nDiagnostic :")
    print(f"  cause     : {diagnostic.cause}")
    print(f"  variables : {', '.join(diagnostic.variables)}")
    print(f"  gravité   : {diagnostic.gravite}")
    print(f"  action    : {diagnostic.action}")
    print("  preuves   :")
    for preuve in diagnostic.preuves:
        print(f"    - {preuve}")

    get_client().flush()  # envoie à Langfuse ce qui reste en attente avant de quitter


if __name__ == "__main__":
    main()
