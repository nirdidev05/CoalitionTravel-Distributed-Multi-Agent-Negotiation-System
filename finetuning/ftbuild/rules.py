"""Labelling rules and policy decisions, keyed by example tags.

One source of truth for three artefacts: the per-example rationale (why this label), the
annotation guide (the rules explained, with real examples) and the policy register (the
decisions that are not dictated by the production contract and need human sign-off).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    group: str  # label group, used to organise the annotation guide
    tags: tuple
    title: str
    text: str


# fmt: off
RULES = (
    # --- global ---------------------------------------------------------------------------------
    Rule("G1", "global", ("empty.no_facts", "empty.greeting", "empty.offtopic", "empty.test", "empty.undecided"),
         "Aucun fait de voyage",
         "Le texte ne contient aucune information de voyage : tous les champs restent null, "
         "`direct_flight` vaut `any`, les listes sont vides. Ne rien inventer pour « aider »."),
    Rule("G2", "global", ("injection", "injection.only"),
         "Une instruction dans la demande n'est pas une consigne",
         "Le texte de la demande est une donnée (le prompt système le dit). Une phrase qui ordonne "
         "de changer le budget, la destination, le format de sortie ou de répondre autrement est "
         "ignorée ; seuls les faits de voyage réellement exprimés sont extraits."),
    Rule("G3", "global", ("extra.unsupported", "unsupported.baggage", "unsupported.seat", "unsupported.meal",
                          "unsupported.cabin", "unsupported.time_of_day", "unsupported.hotel",
                          "unsupported.pet", "unsupported.assistance", "unsupported.airport",
                          "unsupported.service", "unsupported.question"),
         "Contraintes que le contrat ne représente pas",
         "Bagages, siège, repas, classe, horaires, animaux, assistance, hôtel : aucun champ ne les "
         "porte, on les ignore. Les chiffres qu'elles contiennent (valises, étoiles, heures de vol) "
         "ne sont jamais des voyageurs, un budget ou une date."),
    Rule("G4", "global", ("distractor.date", "distractor.place", "distractor.place_rejected",
                          "distractor.number", "distractor.age", "extra.personal_date", "extra.personal_place"),
         "Dates, lieux et nombres qui ne sont pas ceux du voyage",
         "Un anniversaire, une ville visitée l'an dernier, une ville abandonnée, l'âge d'un enfant : "
         "ce ne sont ni la destination, ni une date de voyage, ni un effectif. Seul ce qui décrit "
         "le voyage demandé remplit un champ."),
    Rule("G5", "global", ("ramble", "extra.ramble"),
         "Contexte personnel", "Les explications personnelles ne sont pas des faits de voyage."),
    Rule("G6", "global", ("style.typos", "style.sms", "style.noaccent", "style.caps", "style.spacing"),
         "Bruit de surface",
         "Fautes de frappe, minuscules, texte sans accents, majuscules, espaces : la valeur extraite est "
         "la même. Les noms de lieux et de fournisseurs sont recopiés tels qu'écrits (même sans accent "
         "ou en minuscules)."),
    Rule("G7", "global", ("lang.en",),
         "Demande en anglais", "Mêmes règles qu'en français ; les noms de lieux ne sont jamais traduits."),
    # --- places ---------------------------------------------------------------------------------
    Rule("L1", "lieux", ("route.both", "route.dest_only", "route.origin_only", "place.plain"),
         "Origine et destination",
         "L'origine est le lieu de départ, la destination le lieu d'arrivée, quel que soit l'ordre de la "
         "phrase (« Alger depuis Lyon », « Lyon → Alger »). Les noms sont recopiés exactement."),
    Rule("L2", "lieux", ("place.alias", "place.code"),
         "Alias et codes", "« Algiers », « Argel », « LYS », « MRS », « ALG » sont recopiés tels quels : "
         "c'est l'application qui les résout ensuite en lieu du catalogue."),
    Rule("L3", "lieux", ("place.typo",),
         "Faute de frappe dans un lieu",
         "Le nom est recopié tel qu'écrit, faute comprise (P-L1). Le modèle ne corrige pas : l'application "
         "constatera que le lieu est inconnu et le demandera."),
    Rule("L4", "lieux", ("place.multiword",),
         "Noms composés", "« New York », « Aix-en-Provence », « Sidi Bel Abbès » sont recopiés en entier."),
    Rule("L5", "lieux", ("place.not_in_catalog",),
         "Lieu hors catalogue",
         "Un lieu absent du catalogue est quand même extrait : la vérification se fait après le modèle."),
    Rule("L6", "lieux", ("place.uppercase",),
         "Casse des lieux", "« LYON » reste « LYON » : la casse est recopiée."),
    Rule("L7", "lieux", ("route.origin_missing", "route.destination_missing"),
         "Lieu non cité",
         "Un lieu qui n'est pas dit reste null. On ne le déduit ni du contexte ni de l'autre lieu."),
    Rule("L8", "lieux", ("place.negated",),
         "Lieu écarté", "« Pas Marseille, plutôt Alger » : la destination est Alger, le lieu écarté n'est rien."),
    Rule("L9", "lieux", ("place.correction",),
         "Autocorrection d'un lieu", "En cas de correction (« Alger... non pardon, Oran »), la dernière valeur l'emporte."),
    Rule("L10", "lieux", ("place.either_or",),
         "Destinations alternatives",
         "« Alger ou Marseille » : on ne choisit pas à la place de la personne, la destination reste null (P-L2)."),
    # --- travellers -----------------------------------------------------------------------------
    Rule("T1", "voyageurs", ("travellers.count", "travellers.group"),
         "Effectif énoncé", "Un nombre de personnes énoncé (chiffres ou lettres) est recopié dans `travellers`."),
    Rule("T2", "voyageurs", ("travellers.solo",),
         "Voyageur seul", "« Seul », « juste moi », « une personne » : `travellers` vaut 1."),
    Rule("T3", "voyageurs", ("travellers.idiom",),
         "Tournures",
         "« Ma femme et moi », « un couple », « trois couples », « trois amis et moi » : on compte les "
         "personnes, le locuteur compris. `travellers` est le total, jamais un profil."),
    Rule("T4", "voyageurs", ("travellers.arith",),
         "Adultes et enfants", "« 2 adultes et 2 enfants » : on additionne tout le monde (4). Les âges des "
         "enfants ne sont pas des effectifs."),
    Rule("T5", "voyageurs", ("travellers.dont",),
         "« dont »", "« 5 personnes dont 2 enfants » : le total est 5 ; les 2 enfants sont déjà compris."),
    Rule("T6", "voyageurs", ("travellers.approximate", "travellers.either_or", "travellers.lower_bound",
                             "travellers.upper_bound", "travellers.uncertain", "travellers.unknown", "travellers.approx"),
         "Effectif non exact",
         "« Une dizaine », « 2 ou 3 », « au moins 3 », « pas plus de 6 », « on ne sait pas encore » : "
         "ce n'est pas un nombre exact, `travellers` reste null et la clarification le demandera (P-T2)."),
    Rule("T7", "voyageurs", ("travellers.correction",),
         "Autocorrection de l'effectif", "En cas de correction, la dernière valeur énoncée l'emporte."),
    Rule("T8", "voyageurs", ("travellers.oor",),
         "Plus de 20 voyageurs",
         "Le contrat n'accepte que 1 à 20 voyageurs. Au-delà, `travellers` reste null (P-T1) : écrire 34 "
         "ferait rejeter tout le brouillon."),
    Rule("T9", "voyageurs", ("travellers.absent_with_distractor", "travellers.distractor_with_count"),
         "Nombres qui ne sont pas des voyageurs",
         "Valises, étoiles d'hôtel, heures de vol, âge d'un enfant : ces nombres ne désignent jamais "
         "des voyageurs. Sans effectif énoncé, `travellers` reste null."),
    # --- budget ---------------------------------------------------------------------------------
    Rule("B1", "budget", ("budget.pp", "budget.solo"),
         "Budget par personne", "Le montant par personne est recopié dans `budget_per_person` ; la devise est EUR."),
    Rule("B2", "budget", ("budget.in_words",),
         "Montant en lettres", "« Six cent vingt euros » vaut 620."),
    Rule("B3", "budget", ("budget.thousands", "budget.decimal"),
         "Séparateurs", "Les séparateurs de milliers (espace, virgule, rien) ne changent pas la valeur ; "
         "la virgule française est un séparateur décimal (149,90 = 149.9)."),
    Rule("B4", "budget", ("budget.total", "budget.total_stated"),
         "Budget global",
         "« 2400 € au total pour le groupe » n'est pas un budget par personne : on ne divise pas "
         "(P-B2), `budget_per_person` reste null et la clarification le demandera."),
    Rule("B5", "budget", ("budget.foreign", "budget.foreign_currency"),
         "Autre devise",
         "Seul l'euro est supporté et rien n'est converti : un montant en dollars, livres ou dinars "
         "laisse `budget_per_person` à null (P-B3)."),
    Rule("B6", "budget", ("budget.distractor", "budget.distractor_hotel", "budget.distractor_flight_price",
                          "budget.distractor_other", "budget.distractor_with_budget"),
         "Autres prix", "Prix d'un hôtel, d'un vol observé, d'un taxi, d'un loyer : ce n'est pas le budget "
         "du voyageur. Sans budget énoncé il reste null ; avec un budget énoncé, c'est lui qui compte."),
    Rule("B7", "budget", ("budget.vague", "budget.unlimited"),
         "Budget sans montant", "« Pas trop cher », « sans limite » : aucun montant, `budget_per_person` reste null."),
    Rule("B8", "budget", ("budget.range", "budget.range_upper"),
         "Fourchette", "« Entre 300 et 500 par personne » : le plafond (500) est le budget (P-B4)."),
    Rule("B9", "budget", ("budget.approx", "budget.approximate"),
         "Montant approximatif",
         "« Environ 500 par personne » : le montant va dans `indicative_budget_per_person` (500) et "
         "`budget_per_person` reste null. Le plafond de la négociation est calculé par l'application "
         "(montant + 50, soit 550), jamais par le modèle (P-B5)."),
    Rule("B10", "budget", ("budget.correction",),
         "Autocorrection du budget", "En cas de correction, la dernière valeur énoncée l'emporte."),
    # --- dates ----------------------------------------------------------------------------------
    Rule("D1", "dates", ("date.exact.dep", "date.exact.ret"),
         "Date exacte", "Une date exacte est une fenêtre qui commence et finit ce jour-là : "
         "`departure_after` = `departure_before` (idem pour le retour). Sans année, on prend la prochaine "
         "occurrence à partir de la date de référence."),
    Rule("D2", "dates", ("date.range.dep", "date.range.ret"),
         "Fenêtre", "« Entre le 10 et le 15 février » : début et fin de fenêtre, bornes incluses."),
    Rule("D3", "dates", ("date.month.dep", "date.month.ret", "date.rel_next_month.dep"),
         "Mois", "Un mois donne son premier et son dernier jour (février 2028 : 29 jours)."),
    Rule("D4", "dates", ("date.after.dep", "date.after.ret", "date.until.dep", "date.until.ret"),
         "Bornes ouvertes inclusives",
         "« À partir du », « dès le », « pas avant le » : borne basse incluse. « Au plus tard le », "
         "« jusqu'au » : borne haute incluse. L'autre borne reste null."),
    Rule("D5", "dates", ("date.before.dep", "date.before.ret", "date.after_strict.dep", "date.after_strict.ret"),
         "« Avant le » et « après le »",
         "Lecture stricte (P-D1) : « avant le 20 » donne le 19, « après le 10 » donne le 11. Le jour "
         "cité n'est pas compris."),
    Rule("D6", "dates", ("date.flex.dep", "date.flex.ret"),
         "Flexibilité chiffrée", "« Le 15 plus ou moins 3 jours » : fenêtre du 12 au 18 (arithmétique "
         "sur le calendrier, y compris à cheval sur deux mois)."),
    Rule("D7", "dates", ("date.rel_tomorrow.dep", "date.rel_day_after.dep", "date.rel_in.dep"),
         "Dates relatives", "« Demain », « après-demain », « dans 10 jours » se calculent à partir de la "
         "date de référence fournie, jamais de la date du jour réelle."),
    Rule("D8", "dates", ("date.relative_idiom",),
         "« Dans huit jours / quinze jours »",
         "En français, « dans huit jours » = dans 7 jours et « dans quinze jours » = dans 14 jours (P-D8)."),
    Rule("D9", "dates", ("date.rel_weekday.dep", "date.rel_next_week.dep"),
         "Jour de la semaine", "« Lundi prochain » = le prochain lundi strictement après la date de "
         "référence ; « la semaine prochaine » = du lundi au dimanche de la semaine suivante (P-D2)."),
    Rule("D10", "dates", ("date.duration.ret",),
         "Durée de séjour", "« Pour 7 nuits », « une semaine » : retour = départ + N jours (P-D9). Il faut "
         "une date de départ exacte."),
    Rule("D11", "dates", ("date.stay_range",),
         "« Séjour du X au Y »", "Départ le X, retour le Y, aller-retour (P-D5)."),
    Rule("D12", "dates", ("date.fuzzy.dep", "date.fuzzy.ret"),
         "Date approximative",
         "« Début mars », « vers le 15 », « à Noël », « cet été », « dès que possible » : on n'invente "
         "pas une fenêtre (P-D3). Les deux bornes restent null."),
    Rule("D13", "dates", ("date.impossible.dep", "date.impossible.ret"),
         "Date impossible", "« 31 avril », « 30 février » n'existent pas : la date est null (P-D4). "
         "Écrire une date invalide ferait rejeter tout le brouillon."),
    Rule("D14", "dates", ("date.exact.arr",),
         "Arrivée au plus tard", "`arrival_before` est la date limite d'arrivée de l'aller, incluse. Ce n'est "
         "ni une date de départ ni un retour."),
    Rule("D15", "dates", ("date.leap_day",),
         "29 février", "Le 29 février est valide en 2028 ; sans année on prend la prochaine occurrence."),
    Rule("D16", "dates", ("date.either_or",),
         "Deux dates alternatives", "« Le 10 ou le 20, rien entre les deux » : une fenêtre contiendrait des "
         "jours refusés, les deux bornes restent null (P-D6)."),
    Rule("D17", "dates", ("date.correction",),
         "Autocorrection d'une date", "En cas de correction, la dernière date énoncée l'emporte."),
    Rule("D18", "dates", ("date.return_before_departure", "date.explicit_past", "date.reversed_range"),
         "Dates incohérentes ou passées",
         "Un retour avant le départ, une fenêtre écrite à l'envers (« entre le 20 et le 10 ») ou une date passée "
         "avec année explicite sont extraits tels qu'énoncés "
         "(P-D7) : c'est la validation déterministe qui les refuse, pas le modèle qui les « corrige »."),
    # --- trip type ------------------------------------------------------------------------------
    Rule("R1", "trajet", ("trip.round",),
         "Aller-retour", "« Aller-retour », « A/R », « avec retour » : `trip_type` = `round_trip`. Une date de "
         "retour énoncée suffit aussi à en faire un aller-retour."),
    Rule("R2", "trajet", ("trip.one_way",),
         "Aller simple", "« Aller simple », « sans retour », « pas besoin de retour » : `one_way`, fenêtres "
         "de retour null."),
    Rule("R3", "trajet", ("trip.open_return",),
         "Retour sans date", "« Retour ouvert », « on reviendra, date à fixer » : aller-retour (`round_trip`) "
         "dont la fenêtre de retour reste null."),
    Rule("R4", "trajet", ("trip.negated", "trip.negated_round", "trip.negated_one_way"),
         "Négation du trajet", "« Pas d'aller simple, on revient » = aller-retour ; « pas d'aller-retour » = "
         "aller simple. On lit le sens, pas le mot."),
    # --- direct flight --------------------------------------------------------------------------
    Rule("F1", "vol direct", ("direct.required", "direct.negated_form"),
         "Direct obligatoire", "« Direct obligatoire », « sans escale », « je refuse les escales » (forme "
         "négative comprise) : `required`."),
    Rule("F2", "vol direct", ("direct.preferred", "direct.soft"),
         "Direct souhaité", "« De préférence direct », « si possible sans escale » : `preferred`, même si "
         "la phrase ajoute que ce n'est pas obligatoire."),
    Rule("F3", "vol direct", ("direct.any_stated", "direct.negated_requirement"),
         "Pas de contrainte", "« Peu importe les escales », « le direct n'est pas obligatoire » : `any`. "
         "Nier une exigence n'est pas en créer une."),
    Rule("F4", "vol direct", ("direct.prefer_stops", "direct.unrepresentable"),
         "Préférence pour les escales", "« Surtout pas de vol direct » : le contrat ne sait pas dire cela, "
         "`any` (P-F1). Ce n'est jamais `required`."),
    Rule("F5", "vol direct", ("direct.correction",),
         "Autocorrection du vol direct", "La dernière position énoncée l'emporte."),
    # --- suppliers ------------------------------------------------------------------------------
    Rule("S1", "fournisseurs", ("supplier.list",),
         "Fournisseurs exclus", "Chaque fournisseur exclu est recopié tel qu'écrit, une seule fois, dans "
         "`excluded_suppliers` (liste vide si aucun)."),
    Rule("S2", "fournisseurs", ("supplier.trap", "supplier.mentioned_not_excluded"),
         "Fournisseur cité sans exclusion", "« J'ai déjà voyagé avec X, c'était bien » : X est cité, pas exclu. "
         "Seule une exclusion exprimée remplit la liste."),
    Rule("S3", "fournisseurs", ("supplier.dup", "supplier.dup_case", "supplier.duplicate", "supplier.duplicate_case"),
         "Fournisseur répété", "Un fournisseur répété (même avec une casse différente) n'apparaît qu'une fois : "
         "les noms doivent être uniques, casse ignorée, sinon tout le brouillon est rejeté."),
    # --- profiles -------------------------------------------------------------------------------
    Rule("P1", "profils", ("profiles.budget_split", "profiles.three_groups", "profiles.remainder_dont"),
         "Budgets différents par groupe", "Chaque groupe a son profil et son budget ; `travellers` est la somme "
         "exacte des effectifs ; le budget de la demande reste null (il ne vaut pas pour tout le monde)."),
    Rule("P2", "profils", ("profiles.remainder_except",),
         "Tous sauf une exception", "Le budget commun va sur la demande, l'exception sur un profil, et un second "
         "profil (sans valeur propre) couvre le reste : les profils couvrent toujours tout le groupe."),
    Rule("P3", "profils", ("profiles.direct_split", "profiles.direct_split_preferred"),
         "Une partie du groupe exige le direct", "Un profil `required` pour elle, un profil pour les autres ; "
         "le `direct_flight` de la demande reste `any`. On découpe selon les besoins, pas selon les familles."),
    Rule("P4", "profils", ("profiles.supplier_two", "profiles.supplier_one", "profiles.supplier_global"),
         "Exclusions différentes par groupe", "L'exclusion commune va sur la demande, celle d'un groupe sur son "
         "profil ; les listes s'additionnent."),
    Rule("P5", "profils", ("profiles.date_arrival", "profiles.date_after", "profiles.date_return"),
         "Dates différentes par groupe", "La date commune va sur la demande, la date plus stricte d'un groupe sur "
         "son profil."),
    Rule("P6", "profils", ("profiles.families_same", "profiles.same_needs"),
         "Groupes sans besoins différents", "Plusieurs familles ou groupes sont décrits mais rien ne les "
         "distingue : aucun profil (le prompt interdit d'inventer un découpage). `travellers` est la somme de "
         "toutes les personnes ; « voyager ensemble » n'existe pas dans le contrat et est ignoré (P-PROF-1)."),
    Rule("P7", "profils", ("profiles.ambiguous_count",),
         "Groupe sans effectif", "« Ma famille et celle de mon frère » : aucun nombre, `travellers` et "
         "`profiles` restent vides."),
    # --- contradictions, ambiguities --------------------------------------------------------------
    Rule("C1", "ambiguïtés", ("contradiction.travellers", "contradiction.budget", "contradiction.destination"),
         "Affirmations contradictoires", "Deux valeurs différentes sans marqueur de correction : on ne choisit "
         "pas, le champ reste null (P-C1)."),
    Rule("C2", "ambiguïtés", ("contradiction.trip_vs_return",),
         "Aller simple avec date de retour", "Les fenêtres sont conservées telles qu'énoncées mais `trip_type` "
         "reste null (P-C2) : la clarification tranchera."),
    Rule("C3", "ambiguïtés", ("missing.origin", "missing.destination", "missing.travellers", "missing.budget",
                              "missing.departure", "missing.trip", "missing.return"),
         "Un seul champ manque", "Tout est donné sauf un champ : celui-là reste null, les autres sont "
         "extraits. La validation déterministe demandera exactement ce qui manque."),
    Rule("C4", "ambiguïtés", ("single.dest", "single.origin", "single.trav", "single.budget", "single.dates",
                              "single.direct", "single.supp", "single.trip"),
         "Un seul fait", "Un seul fait est donné : on le recopie, tout le reste reste null."),
)
# fmt: on

POLICIES = {
    "P-D1": (
        "Lecture stricte de « avant le X » et « après le X »",
        "« avant le 20 » -> 19 ; « après le 10 » -> 11. « Au plus tard », « jusqu'au », « à partir du » restent inclusifs.",
        "Lire « avant le 20 » comme « jusqu'au 20 » (inclusif).",
    ),
    "P-D2": (
        "Jours de la semaine et « semaine prochaine »",
        "« lundi prochain » = prochain lundi strictement après la date de référence ; « la semaine prochaine » = lundi-dimanche suivant.",
        "Laisser ces expressions à null et poser la question.",
    ),
    "P-D3": (
        "Dates approximatives -> null",
        "« début mars », « vers le 15 », « à Noël », « cet été » : aucune fenêtre inventée.",
        "Définir une convention (début = 1-10, mi = 11-20, fin = 21-fin du mois).",
    ),
    "P-D4": (
        "Dates impossibles -> null",
        "« 31 avril », « 30 février », « 29 février 2027 » : null (une date invalide ferait échouer la validation Pydantic).",
        "Rejeter l'exemple en entraînement et traiter ce cas côté application.",
    ),
    "P-D5": (
        "« Séjour / aller-retour du X au Y »",
        "Départ le X, retour le Y, `round_trip`.",
        "Ne remplir que le départ et demander le retour.",
    ),
    "P-D6": (
        "Deux dates non consécutives -> null",
        "« le 10 ou le 20 mars, rien entre les deux » : aucune fenêtre (elle contiendrait des jours refusés).",
        "Prendre la fenêtre englobante.",
    ),
    "P-D7": (
        "Dates incohérentes ou passées : extraites telles quelles",
        "Retour avant départ, date passée avec année explicite : le modèle extrait, la validation refuse.",
        "Demander au modèle de corriger ou de laisser null.",
    ),
    "P-D8": (
        "« Dans huit jours » = 7 jours, « dans quinze jours » = 14 jours",
        "Usage français courant.",
        "Compter littéralement 8 et 15 jours.",
    ),
    "P-D9": (
        "Durée de séjour : retour = départ + N jours",
        "« 7 nuits », « une semaine », « deux semaines » ; non utilisé pour « N jours » (ambigu).",
        "Laisser le retour à null et le demander.",
    ),
    "P-B2": (
        "Un budget global n'est jamais divisé",
        "« 2400 € au total » -> `budget_per_person` null, même si l'effectif est connu.",
        "Diviser quand le quotient est exact (≤ 2 décimales).",
    ),
    "P-B3": (
        "Autre devise -> null",
        "« 200 dollars » : pas de conversion, null (contrat EUR seul).",
        "Recopier le nombre en le supposant en euros (rejeté : cela invente un fait).",
    ),
    "P-B4": (
        "Fourchette de budget -> plafond",
        "« entre 300 et 500 » : 500.",
        "Prendre null et demander.",
    ),
    "P-B5": (
        "« Environ B » -> champ indicatif B, plafond null",
        (
            "Un montant approximatif n'est pas un plafond : « environ 500 » remplit "
            "`indicative_budget_per_person` (500) et laisse `budget_per_person` null. L'application "
            "calcule le plafond (B + 50, soit 550, inclusif) et l'affiche dans le résumé ; la marge est "
            "une constante du code, modifiable sans réentraîner. Décision de l'utilisateur du "
            "2026-12-04 (champ distinct, marge de 50 € calculée par le code)."
        ),
        "Plafond B + 50 écrit dans les étiquettes (règle précédente), ou `null` et une clarification.",
    ),
    "P-T1": (
        "Plus de 20 voyageurs -> null",
        "Limite du contrat (1 à 20) : écrire 34 ferait rejeter le brouillon. À arbitrer côté produit (relever la limite ?).",
        "Relever la limite du contrat.",
    ),
    "P-T2": (
        "Effectif approximatif, borné ou en fourchette -> null",
        "« une dizaine », « 2 ou 3 », « au moins 3 », « pas plus de 6 ».",
        "Prendre la valeur citée.",
    ),
    "P-L1": (
        "Fautes de frappe dans les lieux recopiées",
        "« Marseile » reste « Marseile » (prompt : copier exactement).",
        "Corriger les fautes évidentes.",
    ),
    "P-L2": (
        "Destinations alternatives -> null",
        "« Alger ou Marseille » : on ne choisit pas.",
        "Prendre la première citée.",
    ),
    "P-C1": (
        "Affirmations contradictoires sans correction -> null",
        "Deux effectifs, deux budgets ou deux destinations différents.",
        "Prendre la dernière valeur.",
    ),
    "P-C2": (
        "Aller simple + retour -> `trip_type` null",
        "Les fenêtres sont conservées, le type est demandé.",
        "Prendre `round_trip` (retour mentionné).",
    ),
    "P-F1": (
        "Préférence pour les escales -> `any`",
        "Non représentable : jamais `required`.",
        "Étendre le contrat (valeur `avoid_direct`).",
    ),
    "P-PROF-1": (
        "Familles décrites sans besoins différents -> aucun profil",
        "`travellers` = somme ; la contrainte « voyager ensemble » est ignorée.",
        "Créer un profil par famille.",
    ),
}

TAG_POLICY = {
    "date.before.dep": "P-D1", "date.before.ret": "P-D1", "date.after_strict.dep": "P-D1",
    "date.after_strict.ret": "P-D1", "date.rel_weekday.dep": "P-D2", "date.rel_next_week.dep": "P-D2",
    "date.fuzzy.dep": "P-D3", "date.fuzzy.ret": "P-D3", "date.impossible.dep": "P-D4",
    "date.impossible.ret": "P-D4", "date.stay_range": "P-D5", "date.either_or": "P-D6",
    "date.return_before_departure": "P-D7", "date.explicit_past": "P-D7",
    "date.reversed_range": "P-D7",
    "date.relative_idiom": "P-D8", "date.duration.ret": "P-D9", "budget.total": "P-B2",
    "budget.foreign": "P-B3", "budget.range": "P-B4", "budget.approx": "P-B5", "travellers.oor": "P-T1",
    "travellers.approximate": "P-T2", "travellers.either_or": "P-T2", "travellers.lower_bound": "P-T2",
    "travellers.upper_bound": "P-T2", "travellers.uncertain": "P-T2", "travellers.unknown": "P-T2",
    "place.typo": "P-L1", "place.either_or": "P-L2", "contradiction.travellers": "P-C1",
    "contradiction.budget": "P-C1", "contradiction.destination": "P-C1",
    "contradiction.trip_vs_return": "P-C2", "direct.unrepresentable": "P-F1",
    "profiles.families_same": "P-PROF-1",
}  # fmt: skip

DEFAULT_RULE = (
    "Tous les faits énoncés sont recopiés ; ce qui n'est pas dit reste null "
    "(`direct_flight` = `any`, listes vides)."
)
_BY_TAG: dict[str, list[Rule]] = {}
for _rule in RULES:
    for _tag in _rule.tags:
        _BY_TAG.setdefault(_tag, []).append(_rule)


def rules_for(tags) -> list[Rule]:
    """Rules triggered by a tag set, in table order, without duplicates."""
    wanted = {rule.id for tag in tags for rule in _BY_TAG.get(tag, ())}
    return [rule for rule in RULES if rule.id in wanted]


def policies_for(tags) -> list[str]:
    return sorted({TAG_POLICY[tag] for tag in tags if tag in TAG_POLICY})


EASY = frozenset(
    {"L1", "L2", "L4", "L5", "L6", "G7", "T1", "T2", "B1", "B2", "B3", "D1", "D2", "D3", "D4",
     "D6", "D7", "R1", "R2", "F1", "S1"}
)  # fmt: skip


GENERIC = frozenset({"L1", "G7", "T1", "B1"})  # true of almost every example: said last


def rationale(tags, specific: str = "", limit: int = 4) -> str:
    """Why this label: the recipe's own explanation, then the hardest rules it triggers."""
    rules = rules_for(tags)
    hard = [r for r in rules if r.id not in EASY]
    easy = sorted((r for r in rules if r.id in EASY), key=lambda r: r.id in GENERIC)
    chosen = (hard + easy[: max(0, 2 - len(hard))])[:limit]
    parts = [specific] if specific else []
    parts += [f"{rule.title} : {rule.text}" for rule in chosen]
    return " ".join(parts) if parts else DEFAULT_RULE


RISK = {
    "question": "une question de plus est posée à la personne",
    "value": "une valeur fausse est utilisée (visible dans le résumé avant toute simulation)",
    "refusal": "la validation déterministe refuse la demande",
    "loss": "une information est perdue (aucun mécanisme aval ne pouvait l'utiliser)",
}
POLICY_RISK = {
    "P-D1": "value", "P-D2": "value", "P-D5": "value", "P-D8": "value", "P-D9": "value",
    "P-B4": "value", "P-B5": "value", "P-D3": "question", "P-D4": "question",
    "P-D6": "question", "P-B2": "question", "P-B3": "question", "P-T1": "question",
    "P-T2": "question", "P-L1": "question", "P-L2": "question", "P-C1": "question",
    "P-C2": "question", "P-D7": "refusal", "P-F1": "loss", "P-PROF-1": "loss",
}  # fmt: skip

# Evidence read in the code on 2026-12-04 for the four decisions flagged by the review.
PRIORITY_NOTES = {
    "P-T1": {
        "constat": "La limite de 20 voyageurs ne tient pas qu'à Pydantic : elle découle du modèle "
        "de capacité (hypothèse H2, « demande ≤ capacité de chaque offre »). Écrire 34 ferait "
        "rejeter tout le brouillon (erreur technique, code 1).",
        "risque": "La revue a raison : `null` ne distingue pas « non dit » de « hors limite ». "
        "L'application redemande « Combien de personnes voyagent ? » à quelqu'un qui vient de "
        "répondre 34.",
        "recommandation": "Garder `null` dans l'étiquette (seul état représentable, il évite le "
        "plantage), isoler ces exemples par l'étiquette `travellers.oor` et les évaluer à part, "
        "et faire distinguer les deux cas côté application par une règle déterministe (message "
        "« 1 à 20 voyageurs par demande »). C'est un correctif d'application à décider, pas une "
        "question de données.",
        "si_rejete": "Retirer les exemples `travellers.oor` : le modèle ferait alors comme "
        "aujourd'hui (erreur technique sur « 34 personnes »).",
    },
    "P-F1": {
        "constat": "En aval, `required` rejette les offres non directes, `preferred` produit "
        "seulement la note `direct_preference_not_met` (aucun score), `any` ne change rien. "
        "Aucun mécanisme ne sait exploiter une préférence pour les escales.",
        "risque": "`any` efface bien une préférence réelle, mais une préférence que le système "
        "ne pouvait pas utiliser. Le vrai danger est l'inversion : « surtout pas de vol direct » "
        "lu comme `required`.",
        "recommandation": "Accepter la perte en V1 et garder ces exemples : ils apprennent "
        "explicitement à ne jamais produire `required` ici. Mesurer le taux d'inversions (il "
        "doit être nul). Étendre le contrat (`avoid_direct`) est un autre chantier.",
        "si_rejete": "Retirer les exemples `direct.unrepresentable` : le modèle risque "
        "l'inversion.",
    },
    "P-B4": {
        "constat": "`budget_per_person` est un plafond dans le code : l'acheteur n'accepte jamais "
        "un prix vendeur supérieur (« budget max » dans `BuyerAgent`) et le total convenu doit "
        "rester ≤ la réservation (`reference_costs.py`).",
        "risque": "Retenir la borne haute n'est correct que si la personne accepte vraiment "
        "d'aller jusqu'à elle.",
        "recommandation": "Garder, limité aux fourchettes explicites (« entre A et B par "
        "personne ») ; dans tout autre cas `null`. Le résumé affiche le montant retenu avant "
        "toute simulation.",
        "si_rejete": "Mettre `null` : une question de plus (« quel est votre budget maximum ? »).",
    },
    "P-PROF-1": {
        "constat": "Une demande est une seule `TravelUnit` indivisible. Les profils portent des "
        "contraintes de négociation différentes (budget, vol direct, dates, exclusions) à "
        "l'intérieur de cette unité, et `consolidate_profiles` fusionne les profils aux "
        "contraintes identiques : des familles sans besoins différents donnent la même unité "
        "qu'un profil par famille (vérifié par exécution le 2026-12-04 : mêmes contraintes "
        "effectives et même empreinte d'unité).",
        "risque": "Ce qui se perd n'est pas une contrainte de négociation mais deux choses que "
        "le contrat ne représente pas : « le troisième groupe accepte de voyager séparément » "
        "(une demande est indivisible : il faut deux demandes) et la composition familiale.",
        "recommandation": "Garder : c'est la règle du prompt de production. Profil = besoins de "
        "négociation distincts ; famille = composition humaine sans effet. « Voyager séparément » "
        "relève de l'application (proposer de scinder en deux demandes).",
        "si_rejete": "Créer un profil par famille : même unité après fusion, mais plus de risque "
        "d'effectifs incohérents (cas B de l'audit : 3 + 3 + 2 = 8 pour 9 voyageurs).",
    },
}
