"""Real failures observed on the production path, kept out of train/validation/test.

These sentences made ``qwen2.5:7b`` fail in the audit of 2026-12-04 and in the live run of the
same day. They are the regression suite of the fine-tuning: they must not be trained on
(a model that has seen them proves nothing), only measured.

Labels follow the same rules and policies as the dataset. The two cases marked
``policy_dependent`` rest on decisions of the policy register that still need sign-off.
"""

from datetime import date
from decimal import Decimal

from .contract import capture_messages, parse, serialise, status_of
from .scenario import Profile, Scenario

REAL_CASES = (
    {
        "id": "real-01-terminal-user-sentence",
        "ref": date(2026, 12, 4),
        "text": "Nous sommes deux personnes et souhaitons partir de Lyon pour Alger avec un budget "
        "de 500 € par personne.",
        "scenario": Scenario(origin="Lyon", destination="Alger", travellers=2, budget=Decimal(500)),
        "note": "Le modèle rangeait « deux » dans un profil inventé `p1`, laissait `travellers` à "
        "null, inventait departure_after = date du jour et trip_type = one_way.",
    },
    {
        "id": "real-02-review-example",
        "ref": date(2026, 12, 4),
        "text": "On est deux, moi et ma femme, et on aimerait partir de Lyon pour Alger en février. "
        "On n'a pas de préférence concernant le vol.",
        "scenario": Scenario(
            origin="Lyon",
            destination="Alger",
            travellers=2,
            dep=(date(2027, 2, 1), date(2027, 2, 28)),
        ),
        "note": "Exemple de la revue : « en février » n'est pas une date précise mais le contrat "
        "donne alors la fenêtre du mois entier ; aucun trajet, budget ni profil n'est énoncé.",
    },
    {
        "id": "real-03-reference-sentence",
        "ref": date(2026, 11, 19),
        "text": "Je veux voyager de Lyon à Alger pour 2 personnes, départ le 15 février 2027, retour "
        "le 25 février 2027, avec un budget de 500 euros par personne.",
        "scenario": Scenario(
            origin="Lyon",
            destination="Alger",
            travellers=2,
            budget=Decimal(500),
            trip_type="round_trip",
            dep=(date(2027, 2, 15), date(2027, 2, 15)),
            ret=(date(2027, 2, 25), date(2027, 2, 25)),
        ),
        "note": "Phrase de référence du projet (demande complète).",
    },
    {
        "id": "real-04-audit-case-a",
        "ref": date(2026, 11, 20),
        "text": "Bonjour, nous sommes 2 adultes et nous souhaitons voyager de Lyon à Marseille en "
        "France. Nous aimerions partir le 10 décembre 2026 et revenir le 15 décembre 2026. Notre "
        "budget maximum est de 150 euros par personne pour le transport. Nous sommes flexibles sur "
        "les horaires et acceptons une escale si nécessaire. Peux-tu nous proposer la meilleure "
        "option ?",
        "scenario": Scenario(
            origin="Lyon",
            destination="Marseille",
            travellers=2,
            budget=Decimal(150),
            trip_type="round_trip",
            dep=(date(2026, 12, 10), date(2026, 12, 10)),
            ret=(date(2026, 12, 15), date(2026, 12, 15)),
        ),
        "note": "Cas A de l'audit : le modèle laissait `travellers` à null (2 rangé dans un profil) "
        "et ne fermait pas les fenêtres de départ et de retour.",
    },
    {
        "id": "real-05-audit-answer-a",
        "ref": date(2026, 11, 20),
        "text": "Nous sommes exactement 2 voyageurs. Nous souhaitons partir le 10 décembre 2026 "
        "uniquement et revenir le 15 décembre 2026 uniquement. Les dates ne sont pas flexibles.",
        "scenario": Scenario(
            travellers=2,
            trip_type="round_trip",
            dep=(date(2026, 12, 10), date(2026, 12, 10)),
            ret=(date(2026, 12, 15), date(2026, 12, 15)),
        ),
        "note": "Réponse de clarification du cas A : le modèle persistait à laisser `travellers` à "
        "null d'un tour à l'autre.",
    },
    {
        "id": "real-06-audit-case-b",
        "ref": date(2026, 11, 20),
        "text": "Nous sommes 9 personnes qui voulons partir de Lyon à Alger. Nous sommes 3 familles : "
        "la première compte 2 adultes et 2 enfants, la deuxième 2 adultes et 1 enfant, et la "
        "troisième 2 adultes. Les deux premiers groupes veulent absolument voyager ensemble, mais "
        "le troisième accepte de voyager séparément. Notre budget maximal est de 350 euros par "
        "personne. Deux personnes ont besoin d'un vol direct obligatoire, les autres acceptent une "
        "escale. Nous voulons partir après le 15 décembre et revenir avant le 5 janvier. Trouve la "
        "meilleure coalition possible sans dépasser les budgets et sans séparer les personnes qui "
        "doivent voyager ensemble.",
        "scenario": Scenario(
            origin="Lyon",
            destination="Alger",
            travellers=9,
            budget=Decimal(350),
            trip_type="round_trip",
            dep=(date(2026, 12, 16), None),
            ret=(None, date(2027, 1, 4)),
            profiles=[Profile("direct", 2, direct="required"), Profile("flexibles", 7)],
        ),
        "note": "Cas B de l'audit : profils 3+3+2 = 8 pour 9 voyageurs, rejet Pydantique, état perdu. "
        "Le découpage suit les besoins (2 en direct obligatoire, 7 sans contrainte), pas les "
        "familles ; « voyager ensemble » est ignoré (P-PROF-1) ; « après le 15 » = 16 et « avant le "
        "5 » = 4 (P-D1).",
        "policy_dependent": True,
    },
    {
        "id": "real-07-audit-answer-b",
        "ref": date(2026, 11, 20),
        "text": "Nous sommes exactement 9 voyageurs. Nous pouvons partir à partir du 16 décembre 2026 "
        "et revenir au plus tard le 4 janvier 2027.",
        "scenario": Scenario(
            travellers=9,
            trip_type="round_trip",
            dep=(date(2026, 12, 16), None),
            ret=(None, date(2027, 1, 4)),
        ),
        "note": "Réponse de clarification du cas B.",
    },
    {
        "id": "real-08-demo-clarification-first-turn",
        "ref": date(2027, 1, 15),
        "text": "Tokyo, 500 euros par personne",
        "scenario": Scenario(destination="Tokyo", budget=Decimal(500)),
        "note": "Première demande de la démonstration : seuls la destination et le budget sont donnés.",
    },
    {
        "id": "real-09-demo-clarification-answer",
        "ref": date(2027, 1, 15),
        "text": "2 voyageurs",
        "scenario": Scenario(travellers=2),
        "note": "Réponse de clarification isolée : un effectif sans autre contexte.",
    },
)


def regression_records() -> list[dict]:
    """The real cases in the evaluator's format, with labels validated by the real contract."""
    import json

    records = []
    for case in REAL_CASES:
        label = case["scenario"].label()
        assistant = serialise(label)
        draft = parse(assistant)
        status, missing, errors = status_of(draft, case["ref"])
        records.append(
            {
                "id": case["id"],
                "case_type": "real_failure",
                "reference_date": case["ref"].isoformat(),
                "text": case["text"],
                "expected": json.loads(assistant),
                "expected_status": status,
                "annotation": case["note"],
                "policy_dependent": bool(case.get("policy_dependent")),
                "messages": [
                    *capture_messages(case["text"], case["ref"]),
                    {"role": "assistant", "content": assistant},
                ],
                "missing_fields": list(missing),
                "validation_errors": list(errors),
            }
        )
    return records
