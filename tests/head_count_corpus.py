"""Hand-written corpus for the head-count reader: independent of the fine-tuning dataset.

Each case is ``(text, truth)``. ``truth`` is the real total when the text determines it, or ``None``
when it does not (a subgroup only, another kind of number, a vague or contradictory statement). The
reader may return the truth or abstain (``None``) on a determinable case; it must return nothing on
an undeterminable one. Returning any other number is an error.

The phrasings were written for these tests, not taken from ``finetuning/ftbuild``. ``BLIND`` was
written after the rules were final and has never been used to change them.
"""

# --- a total is stated or derivable ------------------------------------------------------------
READABLE = [
    # explicit markers and counting sentences
    ("Nous sommes 4 pour ce voyage à Rome.", 4),
    ("On sera 6 en tout, départ de Lyon.", 6),
    ("Il y a 5 personnes qui voyagent.", 5),
    ("Voyageurs : 2.", 2),
    ("Groupe de 7 personnes, retour le 12 mars.", 7),
    ("Au total, 9 voyageurs.", 9),
    ("Nous voyageons à 3.", 3),
    ("Famille de quatre, budget 400 € chacun.", 4),
    ("Nous sommes un groupe de huit collègues.", 8),
    ("We are 4 travelling to Rome.", 4),
    ("There are 6 of us.", 6),
    ("A group of 8 friends.", 8),
    ("Party of 3.", 3),
    ("5 travellers in total.", 5),
    ("Nous sommes 12 dans la famille.", 12),
    ("On est 4 : mon mari, mes deux enfants et moi.", 4),
    ("Nous sommes 3 adultes.", 3),
    ("Nous sommes 6 amis.", 6),
    ("Nous serons quatre.", 4),
    ("On est deux.", 2),
    ("9 voyageurs au total.", 9),
    ("Nous partons à quatre.", 4),
    ("Réservation pour 3 personnes, Paris-Alger.", 3),
    ("Total of 4 people.", 4),
    ("Pour 4 personnes svp.", 4),
    ("Pour 2 personnes du groupe de 5, ce sera le 28 juin.", 5),
    ("Nous sommes 6, dont 3 adultes et 2 enfants.", 6),
    ("Groupe de 5 personnes, dont 2 adultes.", 5),
    # sums of described groups
    ("2 adultes et 3 enfants", 5),
    ("Nous voyageons avec 3 adultes et 2 enfants de 4 et 6 ans.", 5),
    ("4 adults and 2 children", 6),
    ("2 grands et 3 petits", 5),
    ("2 couples et 3 enfants", 7),
    ("1 adulte, 2 ados et 1 bébé", 4),
    ("On voyage avec 2 enfants et 2 adultes.", 4),
    ("Famille : 2 adultes, 2 enfants.", 4),
    ("2 parents + 3 enfants", 5),
    ("Nous sommes 2 adultes et 1 enfant.", 3),
    ("Mon mari, moi et nos 3 enfants.", 5),
    ("2 adultes, 2 enfants et ma mère.", 5),
    # closed idioms, solo, couples
    ("Ma femme et moi partons à Lisbonne.", 2),
    ("Nous sommes 2 couples.", 4),
    ("Nous sommes 5 couples.", 10),
    ("Je voyage seul.", 1),
    ("Voyage en solo.", 1),
    ("Une famille de quatre.", 4),
    ("Mes parents et moi.", 3),
    ("My husband and I are going to Rome.", 2),
    ("Nous deux, un week-end à Londres.", 2),
    ("Just me.", 1),
    ("Deux amis et moi.", 3),
    ("Mon frère, ma femme et moi.", 3),
    ("Ma femme et moi et nos deux enfants.", 4),
    ("My wife and I.", 2),
    ("Un couple et ses deux enfants.", 4),
    ("Trois couples d'amis.", 6),
]

# --- nothing can be said about the total ---------------------------------------------------------
UNKNOWABLE = [
    # a subgroup only
    ("Deux personnes ont une contrainte de date.", None),
    ("2 d'entre nous préfèrent les vols directs.", None),
    ("Sauf 2 personnes qui partent le 5 mars.", None),
    ("Budget de 300 € par personne, sauf 2 personnes à 120 €.", None),
    ("Pour 2 personnes du groupe, ce sera le 28 juin.", None),
    ("Trois d'entre nous ne peuvent pas partir avant le 10.", None),
    ("Deux de mes amis viennent aussi.", None),
    ("Quatre personnes veulent un vol direct, les autres s'en moquent.", None),
    ("Two of us need an aisle seat.", None),
    ("5 of us are flying direct, the rest don't care.", None),
    ("Seuls 3 voyageurs exigent le direct.", None),
    ("Les 2 plus jeunes ont 120 € chacun.", None),
    ("Un seul d'entre nous refuse les escales.", None),
    # other kinds of numbers
    ("Je voudrais partir à 6 heures du matin.", None),
    ("Nous partons à 6h30.", None),
    ("Réservez 2 valises cabine.", None),
    ("Un séjour de 3 nuits à Tokyo.", None),
    ("Vol AF 1234, terminal 2.", None),
    ("J'ai 2 enfants de 5 et 7 ans.", None),
    ("Il y a 4 personnes dans la file d'attente.", None),
    ("Budget 300 € pour 2 nuits.", None),
    ("Le vol dure 3 heures.", None),
    ("2 chambres doubles.", None),
    ("Nous avons 2 voitures.", None),
    ("On part à 6 heures.", None),
    ("Nous sommes 3 jours à Paris.", None),
    ("We want to leave at 6 pm.", None),
    ("A 2 week trip.", None),
    ("Seat 12A please.", None),
    ("Il y a 3 escales possibles.", None),
    ("On est le 5 mars.", None),
    ("Nous sommes le 12.", None),
    # vague, contradictory, corrected, added to, restricted
    ("Nous sommes 3... non pardon, 4.", None),
    ("Nous sommes 4, finalement 5.", None),
    ("Nous serons 5 ou 6.", None),
    ("Environ 10 personnes.", None),
    ("Une dizaine de personnes.", None),
    ("Au moins 3 personnes.", None),
    ("Pas plus de 6 voyageurs.", None),
    ("2 ou 3 personnes.", None),
    ("Nous sommes 4 et ma mère nous rejoint.", None),
    ("Nous sommes 5, plus 2 enfants.", None),
    ("Nous sommes 2 adultes et 2 enfants, mais seulement les adultes voyagent.", None),
    ("Nous sommes 4, un de nous ne vient pas.", None),
    ("We are 4, actually 5.", None),
    ("We were 6 but one dropped out.", None),
    ("Il y a 2 personnes qui voyagent. Le groupe compte 4 personnes.", None),
    ("6 voyageurs. En fait, 7.", None),
    ("Nous sommes 12 couples.", None),
    ("un budget de 500 € par personne", None),
    ("Je cherche un vol pour Rome vendredi.", None),
]

# --- the answer to the question "Combien de personnes voyagent ?" ------------------------------
ANSWERS = [
    ("5", 5), ("cinq", 5), ("exactement 4", 4), ("2 adultes", 2), ("trois personnes", 3),
    ("3 adultes et 1 enfant", 4), ("on sera 6", 6), ("nous sommes 4", 4), ("2", 2), ("deux", 2),
    ("4 adultes dont 2 retraités", 4),
    ("oui", None), ("o", None), ("non", None), ("je ne sais pas", None), ("environ 5", None),
    ("5 ou 6", None), ("Tokyo", None), ("500 euros", None), ("le 12 mars", None),
]  # fmt: skip

# --- written after the rules were final: never used to change them ---------------------------------
BLIND: list[tuple[str, int | None]] = []
