"""Profile cases: groups with different needs, and the negative cases that must stay empty.

Rule R (production prompt): shared constraints go on the request, only explicit overrides
go on a profile, and profiles are only created for groups with *different needs*. When
profiles exist they cover every traveller, so their counts sum to ``travellers``.
"""

from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from random import Random

from .banks import _bank
from .core import cycle
from .dates import fmt_date, rand_date
from .pools import Pools
from .render import Clause, _pick, cap_first, number_text, strip_accents
from .scenario import Profile, money

GROUPS = {
    "fr": (("adultes", "enfants"), ("adultes", "ados"), ("parents", "enfants"),
           ("seniors", "jeunes"), ("collègues", "stagiaires"), ("étudiants", "professeurs"),
           ("amis", "cousins")),
    "en": (("adults", "children"), ("adults", "teenagers"), ("parents", "kids"),
           ("seniors", "youngsters"), ("colleagues", "interns")),
}  # fmt: skip
BUDGETS = (120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1200)

_bank("fr.prof.budget_split",
    "Nous sommes {a} {g1} et {c} {g2}. Les {g1} ont {b1} chacun, les {g2} {b2}.",
    "{a} {g1} avec un budget de {b1} par personne et {c} {g2} avec {b2} par personne.",
    "Budget par personne : {b1} pour les {a} {g1}, {b2} pour les {c} {g2}.",
    "{a} {g1} (jusqu'à {b1} chacun) et {c} {g2} (jusqu'à {b2} chacun).",
    "Il y a {a} {g1} qui peuvent mettre {b1} et {c} {g2} qui ne peuvent pas dépasser {b2}.",
    "Pour les {g1} ({a}), {b1} par tête ; pour les {g2} ({c}), {b2} par tête.",
    "Groupe 1 : {a} {g1}, {b1} chacun. Groupe 2 : {c} {g2}, {b2} chacun.",
    "Les {a} {g1} ont chacun {b1}. Les {c} {g2} ont chacun {b2}.",
    "{a} {g1} à {b1} max chacun, {c} {g2} à {b2} max chacun.",
    "{a} {g1} à {b1} et {c} {g2} à {b2}, par personne.")  # fmt: skip
_bank("en.prof.budget_split",
    "We are {a} {g1} and {c} {g2}. The {g1} have {b1} each, the {g2} {b2}.",
    "{a} {g1} with {b1} per person and {c} {g2} with {b2} per person.",
    "Budget per head: {b1} for the {a} {g1}, {b2} for the {c} {g2}.",
    "{a} {g1} (up to {b1} each) and {c} {g2} (up to {b2} each).",
    "The {a} {g1} can spend {b1}; the {c} {g2} cannot go above {b2}.",
    "{a} {g1} at {b1} and {c} {g2} at {b2}, per person.",
    "Group 1: {a} {g1}, {b1} each. Group 2: {c} {g2}, {b2} each.",
    "The {a} {g1} have {b1} each. The {c} {g2} have {b2} each.")  # fmt: skip

_bank("fr.prof.direct_split",
    "Nous sommes {n}, dont {k} qui exigent un vol direct ; les {r} autres acceptent les escales.",
    "Sur les {n} voyageurs, {k} ont besoin d'un vol direct obligatoire, les autres sont flexibles.",
    "{k} d'entre nous doivent absolument voyager en direct. Pour les {r} autres, avec ou sans escale.",
    "Groupe de {n} : {k} en vol direct obligatoire et {r} sans contrainte.",
    "{k} personnes ne prennent que des vols directs, les {r} autres n'ont pas de contrainte.",
    "Parmi nos {n} voyageurs, {k} refusent toute escale ; les {r} autres s'en moquent.",
    "Pour {k} d'entre nous le direct est indispensable, pour les {r} autres c'est indifférent.",
    "{n} personnes au total : {k} sans escale obligatoire, {r} avec ou sans escale.",
    "Seuls {k} voyageurs sur {n} exigent le vol direct.",
    "Dans le groupe de {n}, {k} personnes ne peuvent pas faire d'escale, les {r} autres si.")  # fmt: skip
_bank("fr.prof.direct_pref",
    "Nous sommes {n}, dont {k} qui exigent un vol direct ; les {r} autres le préfèrent sans l'exiger.",
    "{k} personnes ont absolument besoin d'un direct, les {r} autres le préféreraient simplement.",
    "Direct obligatoire pour {k} d'entre nous, simple préférence pour les {r} autres.",
    "Sur {n} voyageurs, {k} exigent le direct et {r} le préfèrent.",
    "Pour {k} d'entre nous, pas d'escale du tout ; pour les {r} autres, direct si possible.",
    "{n} personnes : {k} en direct strict, {r} en direct de préférence.",
    "Le vol direct est impératif pour {k} personnes et souhaité pour les {r} autres.",
    "{k} voyageurs sans escale obligatoire, {r} voyageurs plutôt sans escale.")  # fmt: skip
_bank("en.prof.direct_split",
    "We are {n}; {k} need a direct flight, the other {r} accept layovers.",
    "Out of {n} travellers, {k} must have a nonstop flight, the rest are flexible.",
    "{k} of us can only fly direct. For the other {r}, stopovers are fine.",
    "Group of {n}: {k} need nonstop, {r} have no constraint.",
    "{k} people refuse any layover; the other {r} don't mind.",
    "Among our {n}, {k} require a direct flight and {r} don't care.")  # fmt: skip

_bank("fr.prof.direct_one",
    "Nous sommes {n} ; l'un de nous exige un vol direct, les {r} autres sont flexibles.",
    "Sur les {n} voyageurs, un seul a besoin d'un vol direct obligatoire, les autres s'adaptent.",
    "Une personne du groupe de {n} ne peut pas faire d'escale ; pour les {r} autres, avec ou sans.",
    "{n} personnes dont une exige le direct ; les {r} autres n'ont pas de contrainte.",
    "Un seul d'entre nous ({n} au total) refuse toute escale, les autres s'en moquent.",
    "Le vol direct est indispensable pour l'un de nous, indifférent pour les {r} autres ({n} au total).",
    "Parmi nos {n} voyageurs, un seul exige le vol direct.",
    "Dans le groupe de {n}, une personne ne peut pas faire d'escale, les {r} autres si.")  # fmt: skip
_bank("fr.prof.supp_split",
    "Nous sommes {n} : {a} ne veulent pas de {X} et les {c} autres refusent {Y}.",
    "{a} d'entre nous excluent {X}, les {c} autres excluent {Y}.",
    "Parmi les {n}, {a} refusent de voler avec {X} ; les {c} autres ne veulent pas de {Y}.",
    "Groupe 1 ({a} personnes) : pas de {X}. Groupe 2 ({c} personnes) : pas de {Y}.",
    "{a} voyageurs écartent {X}, {c} voyageurs écartent {Y}.",
    "Les {a} premiers ne prennent jamais {X}, les {c} autres jamais {Y}.",
    "{a} personnes : sans {X}. {c} personnes : sans {Y}.",
    "Pour {a} d'entre nous, {X} est exclu ; pour les {c} autres, c'est {Y}.")  # fmt: skip
_bank("fr.prof.supp_one",
    "Nous sommes {n} : {a} refusent {X}, les {c} autres n'ont aucune exclusion.",
    "{a} personnes sur {n} ne veulent pas de {X} ; pour les autres, aucune restriction.",
    "Seuls {a} d'entre nous écartent {X}, les {c} autres prennent n'importe quelle compagnie.",
    "{n} voyageurs, dont {a} qui excluent {X}.",
    "Pour {a} voyageurs, pas de {X}. Les {c} autres n'ont aucune préférence de compagnie.",
    "Sur nos {n}, {a} ne volent jamais avec {X}.")  # fmt: skip
_bank("fr.prof.supp_global",
    "Nous sommes {n} et personne ne veut de {Z}. De plus, {a} d'entre nous refusent {X}.",
    "Pas de {Z} pour tout le monde ; en plus, {a} personnes sur {n} excluent {X}.",
    "{n} voyageurs. Tous excluent {Z}, et {a} d'entre eux excluent aussi {X}.",
    "Excluez {Z} pour le groupe de {n}. {a} personnes refusent en plus {X}.",
    "Sans {Z} pour nous tous ({n}), et sans {X} pour {a} d'entre nous.",
    "Tout le monde écarte {Z}. {a} des {n} voyageurs écartent aussi {X}.")  # fmt: skip
_bank("en.prof.supp_split",
    "We are {n}: {a} won't fly {X} and the other {c} refuse {Y}.",
    "{a} of us exclude {X}, the other {c} exclude {Y}.",
    "Group 1 ({a} people): no {X}. Group 2 ({c} people): no {Y}.",
    "{a} travellers rule out {X}, {c} travellers rule out {Y}.",
    "{a} people: without {X}. {c} people: without {Y}.",
    "Out of {n}, {a} refuse {X} and {c} refuse {Y}.")  # fmt: skip

_bank("fr.prof.date_arrival",
    "Il faut arriver au plus tard le {d0}, mais {k} d'entre nous doivent être là le {d1} au plus tard.",
    "Arrivée au plus tard le {d0} pour tout le monde ; {k} personnes doivent arriver au plus tard le {d1}.",
    "Nous sommes {n}. Arrivée maximum le {d0}, sauf pour {k} personnes : le {d1} au plus tard.",
    "{k} voyageurs sur {n} ont un impératif : arriver le {d1} au plus tard. Les autres ont jusqu'au {d0}.",
    "Arriver au plus tard le {d0} (et le {d1} pour {k} d'entre nous).",
    "Date limite d'arrivée : le {d0}. Pour {k} personnes du groupe de {n}, ce sera le {d1}.",
    "Les {n} doivent arriver au plus tard le {d0}, {k} d'entre eux au plus tard le {d1}.",
    "Arrivée au plus tard le {d0}, sauf {k} voyageurs qui doivent être là le {d1}.")  # fmt: skip
_bank("fr.prof.date_after",
    "Départ à partir du {d0} pour tous, mais {k} d'entre nous ne peuvent partir qu'à partir du {d1}.",
    "Nous sommes {n} ; départ possible dès le {d0}, sauf pour {k} personnes : pas avant le {d1}.",
    "Pas de départ avant le {d0}. Pour {k} voyageurs sur {n}, pas avant le {d1}.",
    "Départ au plus tôt le {d0} ; {k} d'entre nous au plus tôt le {d1}.",
    "{n} voyageurs, départ à partir du {d0}. {k} d'entre eux ne sont libres qu'à partir du {d1}.",
    "Tout le monde peut partir à partir du {d0}, sauf {k} personnes (à partir du {d1}).")  # fmt: skip
_bank("fr.prof.date_return",
    "Retour au plus tard le {d0} ; pour {k} d'entre nous, retour au plus tard le {d1}.",
    "Nous sommes {n}. Aller-retour, retour le {d0} au plus tard, sauf {k} personnes : le {d1} au plus tard.",
    "Aller-retour pour {n} voyageurs. Retour maximum le {d0}, et le {d1} pour {k} d'entre eux.",
    "On rentre tous au plus tard le {d0}, mais {k} personnes doivent être rentrées le {d1} au plus tard.",
    "Retour avant la fin : le {d0} au plus tard ; {k} voyageurs sur {n} le {d1} au plus tard.",
    "Aller-retour, {n} personnes, retour le {d0} au plus tard (le {d1} au plus tard pour {k} d'entre nous).")  # fmt: skip
_bank("en.prof.date_arrival",
    "We must arrive by {d0}, but {k} of us need to be there by {d1} at the latest.",
    "Arrival by {d0} for everyone; {k} people must arrive by {d1} at the latest.",
    "We are {n}. Latest arrival {d0}, except for {k} people: {d1}.",
    "{k} of {n} travellers must land by {d1}. The others have until {d0}.")  # fmt: skip

_bank("fr.prof.three_budget",
    "Nous sommes {n} répartis en trois familles : {a} personnes à {b1} chacune, {b} personnes à {b2} chacune et {c} personnes à {b3} chacune.",
    "Famille 1 : {a} personnes, {b1} par tête. Famille 2 : {b} personnes, {b2} par tête. Famille 3 : {c} personnes, {b3} par tête.",
    "Trois groupes : {a} voyageurs avec {b1} chacun, {b} avec {b2} chacun, {c} avec {b3} chacun.",
    "La famille A ({a}) a {b1} par personne, la B ({b}) {b2}, la C ({c}) {b3}.",
    "{n} voyageurs : {a} à {b1}, {b} à {b2} et {c} à {b3} par personne.",
    "Premier groupe : {a} personnes, budget de {b1} chacune ; deuxième : {b} personnes, {b2} ; troisième : {c} personnes, {b3}.",
    "Les {a} premiers ont {b1} chacun, les {b} suivants {b2}, les {c} derniers {b3}.",
    "On est trois groupes : {a} à {b1} max, {b} à {b2} max, {c} à {b3} max, par personne.")  # fmt: skip
_bank("en.prof.three_budget",
    "We are {n} in three families: {a} people at {b1} each, {b} at {b2} each and {c} at {b3} each.",
    "Family 1: {a} people, {b1} per head. Family 2: {b} people, {b2} per head. Family 3: {c} people, {b3} per head.",
    "Three groups: {a} travellers with {b1} each, {b} with {b2} each, {c} with {b3} each.",
    "{n} travellers: {a} at {b1}, {b} at {b2} and {c} at {b3} per person.")  # fmt: skip

_bank("fr.prof.families_same",
    "Nous sommes {n} personnes en {g} familles : {desc}.",
    "{g} familles voyagent ensemble : {desc}. Au total, {n} personnes.",
    "Notre groupe ({n} personnes) compte {g} familles : {desc}.",
    "Voici le groupe : {desc}. Ça fait {n} personnes.",
    "{n} voyageurs, {g} familles : {desc}.",
    "On est {g} familles : {desc}.")  # fmt: skip
_bank("fr.prof.families_tail",
    "", "", " Les deux premières familles veulent absolument voyager ensemble.",
    " Tout le monde a les mêmes contraintes.", " Les familles préfèrent voyager groupées.",
    " Rien de particulier pour l'une ou l'autre famille.")  # fmt: skip

_bank("fr.prof.except",
    "Nous sommes {n} avec {B} chacun, sauf {who} qui {have_only} {b}.",
    "Budget de {B} par personne pour tous, à l'exception de {who} ({b}).",
    "{n} voyageurs, tous à {B} max, sauf {who} qui {have_only} {b}.",
    "Tout le monde peut mettre {B}, sauf {who} : {b} maximum.",
    "{n} personnes, {B} chacune. Exception : {who}, {b} au plus.",
    "Le budget est de {B} par tête, mais {who} ne {can} pas dépasser {b}.")  # fmt: skip
_bank("fr.prof.dont",
    "{n} personnes dont {k} avec un budget de {b} ; les {r} autres ont {B}.",
    "Sur {n} voyageurs, {k} ne dépassent pas {b} et les {r} autres vont jusqu'à {B}.",
    "{k} d'entre nous : {b} par personne. Les {r} autres : {B} par personne.",
    "Nous sommes {n} ; {k} ont {b} chacun et {r} ont {B} chacun.",
    "{k} voyageurs à {b} maximum, {r} voyageurs à {B} maximum, par personne.",
    "Parmi les {n}, {k} ont {b} de budget et les {r} autres {B}.")  # fmt: skip
_bank("en.prof.except",
    "We are {n} with {B} each, except {who} who {have_only} {b}.",
    "Budget of {B} per person for everyone, except {who} ({b}).",
    "{n} travellers, all at {B} max, except {who} with {b}.",
    "Everyone can spend {B}, except {who}: {b} at most.")  # fmt: skip
_bank("en.prof.dont",
    "{n} people, {k} of them on a {b} budget; the other {r} have {B}.",
    "Out of {n} travellers, {k} won't exceed {b} and the other {r} go up to {B}.",
    "{k} of us: {b} per person. The other {r}: {B} per person.",
    "We are {n}; {k} have {b} each and {r} have {B} each.")  # fmt: skip

_bank("fr.prof.same_needs",
    "{a} adultes et {c} enfants, mêmes conditions pour tout le monde.",
    "Nous sommes {n}, répartis en {g} groupes, mais tout le monde a exactement les mêmes besoins.",
    "{g} familles avec les mêmes contraintes : {n} personnes au total.",
    "{n} personnes, {g} couples, aucune exigence particulière pour l'un ou l'autre.",
    "{a} adultes et {c} enfants, pas de besoins différents.",
    "{n} voyageurs en {g} sous-groupes, tous avec les mêmes conditions.",
    "{g} groupes d'amis, soit {n} personnes, mêmes attentes pour tous.",
    "On est {n} (adultes et enfants confondus), personne n'a d'exigence différente.")  # fmt: skip
_bank("en.prof.same_needs",
    "{a} adults and {c} children, same conditions for everyone.",
    "We are {n}, split into {g} groups, but everybody has exactly the same needs.",
    "{g} families with the same constraints: {n} people in total.",
    "{n} travellers in {g} subgroups, all with the same conditions.")  # fmt: skip
_bank("fr.prof.ambiguous",
    ("Ma famille et celle de mon frère voyagent ensemble.", ("profiles.ambiguous_count",)),
    ("Nous sommes deux familles, avec des enfants.", ("profiles.ambiguous_count",)),
    ("Trois couples et leurs enfants.", ("profiles.ambiguous_count",)),
    ("Toute la famille vient, grands-parents compris.", ("profiles.ambiguous_count",)),
    ("Mon équipe de foot au complet.", ("profiles.ambiguous_count",)),
    ("La classe entière.", ("profiles.ambiguous_count",)),
    ("Mes parents, mes frères et sœurs et leurs conjoints.", ("profiles.ambiguous_count",)),
    ("Les grands-parents, les parents et les petits-enfants.", ("profiles.ambiguous_count",)),
    ("Mon club de randonnée.", ("profiles.ambiguous_count",)),
    ("Mon groupe d'amis habituel.", ("profiles.ambiguous_count",)))  # fmt: skip
_bank("en.prof.ambiguous",
    ("My family and my brother's family are travelling together.", ("profiles.ambiguous_count",)),
    ("We are two families, with children.", ("profiles.ambiguous_count",)),
    ("Three couples and their kids.", ("profiles.ambiguous_count",)),
    ("The whole family is coming, grandparents included.", ("profiles.ambiguous_count",)),
    ("My entire football team.", ("profiles.ambiguous_count",)),
    ("The whole class.", ("profiles.ambiguous_count",)),
    ("My parents, my siblings and their partners.", ("profiles.ambiguous_count",)),
    ("Grandparents, parents and grandchildren.", ("profiles.ambiguous_count",)))  # fmt: skip


@dataclass
class ProfileCase:
    clauses: list[Clause]
    tags: list[str]
    rationale: str
    suppress: set[str] = field(default_factory=set)
    policy: list[str] = field(default_factory=list)
    # False when the case's own sentence names only the size of an exceptional group: the label
    # still carries the total, so the ordinary head-count sentence must say it (see recipes_b).
    total_stated: bool = True


def states_total(template: str) -> bool:
    """Does this sentence give the head count: the total itself, or the sizes of both groups?"""
    return "{n}" in template or ("{k}" in template and "{r}" in template)


def slug(word: str) -> str:
    return strip_accents(word).lower().replace(" ", "-")


def _distinct_budgets(rng: Random, count: int) -> list[Decimal]:
    return [Decimal(value) for value in rng.sample(BUDGETS, count)]


def _numbers(rng: Random, lang: str):
    style = rng.choice(("digit", "digit", "digit", "word"))
    return lambda value: number_text(value, lang, style)


def _money(rng: Random, lang: str):
    return lambda value: money(value, lang, rng)[0]


def _pool_names(pools: Pools, names: dict, rng: Random, count: int) -> list[str]:
    pool = names[pools.split]
    return rng.sample(pool, count)


def case_budget_split(sc, rng, pools, ref, lang, names) -> ProfileCase:
    g1, g2 = rng.choice(GROUPS[lang])
    a, c = rng.randint(2, 5), rng.randint(2, 5)
    b1, b2 = sorted(_distinct_budgets(rng, 2), reverse=True)
    nt, mt = _numbers(rng, lang), _money(rng, lang)
    sc.travellers, sc.budget = a + c, None
    sc.profiles = [Profile(slug(g1), a, budget=b1), Profile(slug(g2), c, budget=b2)]
    template, extra = _pick(pools, f"{lang}.prof.budget_split", rng)
    text = template.format(a=nt(a), c=nt(c), g1=g1, g2=g2, b1=mt(b1), b2=mt(b2))
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=["profiles.budget_split", *extra])],
        ["profiles.budget_split"],
        "Deux groupes ont des budgets différents : deux profils portent chacun leur budget ; "
        "`travellers` est la somme des effectifs ; le budget de la demande reste null car il "
        "n'est pas valable pour tout le monde.",
        suppress={"trav", "budget"},
    )


def case_direct_split(sc, rng, pools, ref, lang, names) -> ProfileCase:
    singular = lang == "fr" and rng.random() < 0.15
    n = rng.randint(4, 12)
    k = 1 if singular else rng.randint(2, n - 2)
    preferred = lang == "fr" and not singular and rng.random() < 0.35
    nt = _numbers(rng, lang)
    sc.travellers = n
    sc.direct = "any"
    if preferred:
        sc.profiles = [
            Profile("direct", k, direct="required"),
            Profile("preferes", n - k, direct="preferred"),
        ]
        key = "fr.prof.direct_pref"
    else:
        other = "flexibles" if lang == "fr" else "flexible"
        sc.profiles = [Profile("direct", k, direct="required"), Profile(other, n - k)]
        key = "fr.prof.direct_one" if singular else f"{lang}.prof.direct_split"
    template, extra = _pick(pools, key, rng)
    text = template.format(n=nt(n), k=nt(k), r=nt(n - k))
    tag = "profiles.direct_split_preferred" if preferred else "profiles.direct_split"
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=[tag, *extra])],
        [tag],
        "Une partie du groupe exige le vol direct : un profil `required` pour elle, un profil "
        "pour les autres (sans contrainte propre, ou `preferred`) ; le `direct_flight` de la "
        "demande reste `any` car la contrainte ne vaut pas pour tout le monde. "
        "Le découpage suit les besoins, pas la composition des familles.",
        suppress={"trav", "direct"},
    )


def case_supplier_split(sc, rng, pools, ref, lang, names) -> ProfileCase:
    n = rng.randint(4, 10)
    a = rng.randint(2, n - 2)
    c = n - a
    nt = _numbers(rng, lang)
    x, y, z = _pool_names(pools, names, rng, 3)
    sc.travellers = n
    variant = cycle(rng, ("two", "one", "global", "two")) if lang == "fr" else "two"
    if variant == "two":
        sc.profiles = [Profile("groupe-1", a, excluded=[x]), Profile("groupe-2", c, excluded=[y])]
        key, rationale = (
            f"{lang}.prof.supp_split",
            (
                "Deux groupes excluent des fournisseurs différents : l'exclusion est portée par chaque "
                "profil (une liste), la liste de la demande reste vide."
            ),
        )
    elif variant == "one":
        sc.profiles = [Profile("groupe-1", a, excluded=[x]), Profile("groupe-2", c)]
        key, rationale = (
            "fr.prof.supp_one",
            (
                "Seule une partie du groupe exclut un fournisseur : un profil porte l'exclusion, l'autre "
                "profil hérite (excluded_suppliers null), la demande garde une liste vide."
            ),
        )
    else:
        sc.excluded = [z]
        sc.profiles = [Profile("groupe-1", a, excluded=[x]), Profile("groupe-2", c)]
        key, rationale = (
            "fr.prof.supp_global",
            (
                "Une exclusion vaut pour tout le monde (liste de la demande) et une autre seulement pour "
                "une partie (profil) : les listes s'additionnent, jamais l'une ne remplace l'autre."
            ),
        )
    if lang == "en":
        sc.profiles[0].pid, sc.profiles[1].pid = "group-1", "group-2"
    template, extra = _pick(pools, key, rng)
    text = template.format(n=nt(n), a=nt(a), c=nt(c), X=x, Y=y, Z=z)
    tag = f"profiles.supplier_{variant}"
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=[tag, *extra])],
        [tag],
        rationale,
        suppress={"trav", "supp"},
    )


def case_date_override(sc, rng, pools, ref, lang, names) -> ProfileCase:
    n = rng.randint(4, 10)
    k = rng.randint(2, n - 2)
    r = n - k
    nt = _numbers(rng, lang)
    variant = cycle(rng, ("arrival", "after", "return", "arrival")) if lang == "fr" else "arrival"
    d0 = rand_date(ref, rng, 50, 330)
    sc.travellers = n
    group2 = "groupe-2" if lang == "fr" else "group-2"
    group1 = "groupe-1" if lang == "fr" else "group-1"
    sc.dep, sc.ret, sc.arrival_before, sc.trip_type = (None, None), (None, None), None, None
    if variant == "arrival":
        d1 = d0 - timedelta(days=rng.randint(3, 12))
        sc.arrival_before = d0
        sc.profiles = [Profile(group1, k, arrival_before=d1), Profile(group2, r)]
        rationale = (
            "Une date limite d'arrivée vaut pour tout le monde (demande) et une date plus stricte "
            "pour une partie du groupe (profil) : le profil ne porte que son dépassement."
        )
    elif variant == "after":
        d1 = d0 + timedelta(days=rng.randint(2, 10))
        sc.dep = (d0, None)
        sc.profiles = [Profile(group1, k, dep_after=d1), Profile(group2, r)]
        rationale = (
            "Départ au plus tôt le jour d0 pour tous (demande) et plus tard pour une partie du "
            "groupe (profil)."
        )
    else:
        d1 = d0 - timedelta(days=rng.randint(2, 8))
        sc.trip_type, sc.ret = "round_trip", (None, d0)
        sc.profiles = [Profile(group1, k, ret_before=d1), Profile(group2, r)]
        rationale = (
            "Aller-retour : date limite de retour commune (demande) et plus stricte pour une partie "
            "du groupe (profil). Les dates de départ ne sont pas données, elles restent null."
        )
    key = {
        "arrival": "prof.date_arrival",
        "after": "prof.date_after",
        "return": "prof.date_return",
    }[variant]
    template, extra = _pick(pools, f"{lang}.{key}", rng)
    style = rng.choice(("long", "long", "abbr"))
    text = template.format(
        n=nt(n),
        k=nt(k),
        d0=fmt_date(d0, ref, rng, lang, style if lang == "fr" else None),
        d1=fmt_date(d1, ref, rng, lang, style if lang == "fr" else None),
    )
    tag = f"profiles.date_{variant}"
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=[tag, *extra])],
        [tag],
        rationale,
        suppress={"trav", "dates", "trip", "arr"},
        total_stated=states_total(template),
    )


def _ordinal(i: int, lang: str) -> str:
    words = {
        "fr": ("première", "deuxième", "troisième", "quatrième"),
        "en": ("first", "second", "third", "fourth"),
    }[lang]
    return words[i]


def _family_text(adults: int, children: int) -> str:
    parts = [f"{adults} adulte{'s' if adults > 1 else ''}"]
    if children:
        parts.append(f"{children} enfant{'s' if children > 1 else ''}")
    return " et ".join(parts)


def case_three_groups(sc, rng, pools, ref, lang, names) -> ProfileCase:
    a, b, c = (rng.randint(2, 5) for _ in range(3))
    nt, mt = _numbers(rng, lang), _money(rng, lang)
    budgets = _distinct_budgets(rng, 3)
    sc.travellers, sc.budget = a + b + c, None
    ids = (
        ("famille-1", "famille-2", "famille-3")
        if lang == "fr"
        else ("family-1", "family-2", "family-3")
    )
    sc.profiles = [Profile(ids[0], a, budget=budgets[0]), Profile(ids[1], b, budget=budgets[1]),
                   Profile(ids[2], c, budget=budgets[2])]  # fmt: skip
    template, extra = _pick(pools, f"{lang}.prof.three_budget", rng)
    text = template.format(
        n=nt(a + b + c), a=nt(a), b=nt(b), c=nt(c),
        b1=mt(budgets[0]), b2=mt(budgets[1]), b3=mt(budgets[2]),
    )  # fmt: skip
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=["profiles.three_groups", *extra])],
        ["profiles.three_groups"],
        "Trois groupes avec trois budgets : trois profils ; la somme des trois effectifs doit "
        "être exactement `travellers` (un décalage d'une unité invalide tout le brouillon).",
        suppress={"trav", "budget"},
    )


def case_families_same(sc, rng, pools, ref, lang, names) -> ProfileCase:
    """Hard negative: several described families, no different needs -> no profile."""
    count = rng.randint(2, 4)
    families = [(rng.randint(1, 3), rng.randint(0, 3)) for _ in range(count)]
    total = sum(a + c for a, c in families)
    sc.travellers, sc.profiles = total, []
    items = [
        f"la {_ordinal(i, 'fr')} compte {_family_text(a, c)}" for i, (a, c) in enumerate(families)
    ]
    description = ", ".join(items[:-1]) + " et " + items[-1]
    nt = _numbers(rng, "fr")
    template, extra = _pick(pools, "fr.prof.families_same", rng)
    tail, tail_extra = _pick(pools, "fr.prof.families_tail", rng)
    text = template.format(n=nt(total), g=nt(count), desc=description) + tail
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=["profiles.families_same", *extra, *tail_extra])],
        ["profiles.families_same"],
        "Plusieurs familles sont décrites mais aucun besoin différent n'est exprimé : profiles reste "
        "vide, `travellers` est la somme de toutes les personnes. Une contrainte comme « voyager "
        "ensemble » n'existe pas dans le contrat : elle est ignorée.",
        suppress={"trav"},
        policy=["P-PROF-1"],
    )


def case_remainder(sc, rng, pools, ref, lang, names) -> ProfileCase:
    n = rng.randint(4, 12)
    variant = cycle(rng, ("except", "dont"))
    k = rng.randint(1, min(4, n - 2)) if variant == "except" else rng.randint(2, min(4, n - 2))
    r = n - k
    nt, mt = _numbers(rng, lang), _money(rng, lang)
    big, small = Decimal(rng.choice(BUDGETS[4:])), Decimal(rng.choice(BUDGETS[:4]))
    sc.travellers = n
    if variant == "except":
        sc.budget = big
        sc.profiles = [
            Profile("exception", k, budget=small),
            Profile("autres" if lang == "fr" else "others", r),
        ]
        who = (
            ("l'un de nous" if lang == "fr" else "one of us")
            if k == 1
            else (f"{nt(k)} d'entre nous" if lang == "fr" else f"{nt(k)} of us")
        )
        have_only = (
            ("n'a que" if k == 1 else "n'ont que")
            if lang == "fr"
            else ("only has" if k == 1 else "only have")
        )
        can = "peut" if k == 1 else "peuvent"
        template, extra = _pick(pools, f"{lang}.prof.except", rng)
        text = template.format(
            n=nt(n), B=mt(big), b=mt(small), who=who, have_only=have_only, can=can
        )
        rationale = (
            "Un budget vaut pour tout le monde (demande) sauf pour une exception (profil) : la demande "
            "porte le budget commun, un profil porte l'exception, un second profil (sans valeur propre) "
            "couvre le reste du groupe."
        )
    else:
        sc.budget = None
        sc.profiles = [Profile("budget-serre" if lang == "fr" else "tight", k, budget=small),
                       Profile("budget-large" if lang == "fr" else "wide", r, budget=big)]  # fmt: skip
        template, extra = _pick(pools, f"{lang}.prof.dont", rng)
        text = template.format(n=nt(n), k=nt(k), r=nt(r), b=mt(small), B=mt(big))
        rationale = (
            "Deux parties du groupe ont chacune leur budget, rien n'est dit « pour tout le monde » : "
            "deux profils portent leurs budgets, le budget de la demande reste null."
        )
    tag = f"profiles.remainder_{variant}"
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=[tag, *extra])],
        [tag],
        rationale,
        suppress={"trav", "budget"},
        total_stated=states_total(template),
    )


def case_same_needs(sc, rng, pools, ref, lang, names) -> ProfileCase:
    a, c = rng.randint(1, 4), rng.randint(1, 4)
    groups = rng.randint(2, 4)
    n = a + c
    nt = _numbers(rng, lang)
    sc.travellers, sc.profiles = n, []
    template, extra = _pick(pools, f"{lang}.prof.same_needs", rng)
    text = template.format(a=nt(a), c=nt(c), n=nt(n), g=nt(groups))
    return ProfileCase(
        [Clause(cap_first(text), "profile", tags=["profiles.same_needs", *extra])],
        ["profiles.same_needs"],
        "Les groupes cités ont les mêmes besoins : on ne crée aucun profil (le prompt de production "
        "interdit d'inventer une répartition) ; seul `travellers` est renseigné.",
        suppress={"trav"},
    )


def case_ambiguous_count(sc, rng, pools, ref, lang, names) -> ProfileCase:
    sc.travellers, sc.profiles = None, []
    template, extra = _pick(pools, f"{lang}.prof.ambiguous", rng)
    return ProfileCase(
        [Clause(template, "profile", tags=["profiles.ambiguous_count", *extra])],
        ["profiles.ambiguous_count"],
        "Des groupes sont nommés sans effectif chiffré : on ne peut ni additionner ni inventer. "
        "`travellers` reste null et profiles vide ; la clarification demandera le nombre.",
        suppress={"trav"},
    )


CASES = {
    "budget_split": case_budget_split,
    "direct_split": case_direct_split,
    "supplier_split": case_supplier_split,
    "date_override": case_date_override,
    "three_groups": case_three_groups,
    "families_same": case_families_same,
    "remainder": case_remainder,
    "same_needs": case_same_needs,
    "ambiguous_count": case_ambiguous_count,
}
