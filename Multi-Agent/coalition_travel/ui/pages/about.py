"""Page « Comprendre CoalitionTravel » : le principe, expliqué sans jargon."""

import streamlit as st

STEPS = (
    (
        "1. Comprendre",
        (
            "Un **modèle de langage local** (Qwen2.5-7B affiné) lit votre phrase et la "
            "transforme en champs précis : lieux, dates, budget, nombre de voyageurs."
        ),
    ),
    (
        "2. Vérifier",
        (
            "Des **règles déterministes** (sans IA) contrôlent ces champs, relisent le "
            "texte, et posent une question dès qu'un point est incertain : on ne devine jamais."
        ),
    ),
    (
        "3. Négocier",
        (
            "Des **agents** discutent le prix : un *acheteur* (qui défend le groupe) face à "
            "un *vendeur* qui concède par paliers. Le prix de groupe est plus bas que le prix seul."
        ),
    ),
    (
        "4. Grouper",
        (
            "Le système compare **toutes les façons de regrouper** les demandes et retient "
            "celle qui économise le plus, avec une preuve d'optimalité (plusieurs algorithmes exacts)."
        ),
    ),
    (
        "5. Partager",
        (
            "L'économie est répartie avec la **valeur de Shapley** : chacun reçoit sa "
            "contribution moyenne au groupe, arrondie au centime, la somme tombe juste."
        ),
    ),
)


def render(client) -> None:
    st.title("Comprendre CoalitionTravel")
    st.markdown(
        """
**CoalitionTravel simule une idée simple : acheter un voyage à plusieurs coûte moins cher qu'acheter seul.**
Vous décrivez votre voyage avec vos mots ; le système retrouve d'autres demandes compatibles, négocie le
prix du groupe avec les vendeurs et partage l'économie de façon équitable. *Tout est simulé : le catalogue
et les vendeurs sont fictifs, aucune réservation n'est faite.*
"""
    )
    columns = st.columns(5)
    steps = [(title, text) for title, text in STEPS]
    for column, (title, text) in zip(columns, steps):
        with column:
            st.subheader(title)
            st.markdown(text)
    st.divider()
    st.subheader("Pourquoi des agents qui négocient ?")
    st.markdown(
        """
Un prix de groupe n'est pas une formule : il dépend de la taille du groupe, de la capacité de l'offre et de
la marge que le vendeur accepte de céder. Chaque coalition candidate est donc **réellement négociée** entre
un acheteur-mandataire et un vendeur ; les échanges (offres, contre-offres, concessions) sont conservés et
consultables page *Agents et négociation*.
"""
    )
    st.subheader("Où est l'IA, et où elle n'est pas")
    st.markdown(
        """
- **Le LLM intervient une seule fois, au début** : pour lire votre phrase. Il ne fixe ni prix, ni coalition,
  ni partage.
- **Tout le reste est déterministe et vérifiable** : mêmes entrées, mêmes résultats, empreintes
  cryptographiques, contrôles croisés.
- **Le RAG (page Documents)** aide à *lire des documents* ; il est volontairement isolé du moteur de calcul.
"""
    )
    st.subheader("À quoi sert chaque page ?")
    st.markdown(
        "| Page | À quoi elle sert | Faut-il une simulation avant ? |\n"
        "|---|---|---|\n"
        "| **Simulation complète** | écrire une demande, la valider, lancer négociations + coalitions + partage | non : c'est elle qui lance |\n"
        "| **Agents et négociation** | voir qui a négocié et les offres échangées | oui |\n"
        "| **Formation des coalitions** | voir les groupes comparés et celui qui est retenu | oui |\n"
        "| **Allocation Shapley** | voir la part de chacun dans l'économie | oui |\n"
        "| **Tester le modèle LLM** | vérifier ce que le modèle comprend d'un texte (JSON, champs, anomalies) | non, et ne crée **aucune** coalition |\n"
        "| **Tableau de bord** | état d'Ollama, du modèle, de la base, compteurs | non |\n"
        "| **Historique et traçabilité** | retrouver et exporter toutes les exécutions | non |\n"
        "| **Documents (RAG)** | interroger des documents, avec les sources | non, indépendant du moteur |"
    )
    st.info(
        "Astuce : commencez par **Simulation complète** avec l'exemple « demande couverte par le "
        "catalogue », puis ouvrez les pages de détail pour voir négociations, coalitions et partage."
    )
