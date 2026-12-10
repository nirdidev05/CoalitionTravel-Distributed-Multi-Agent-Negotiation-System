"""Static vocabulary: calendar names, number words, place and supplier pools, reference dates."""

from datetime import date

FR_MONTHS = (
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
)  # fmt: skip
FR_ABBR = (
    "janv.", "févr.", "mars", "avr.", "mai", "juin",
    "juil.", "août", "sept.", "oct.", "nov.", "déc.",
)  # fmt: skip
EN_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
EN_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
FR_WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
EN_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

FR_NUMBERS = {
    1: "un", 2: "deux", 3: "trois", 4: "quatre", 5: "cinq", 6: "six", 7: "sept", 8: "huit",
    9: "neuf", 10: "dix", 11: "onze", 12: "douze", 13: "treize", 14: "quatorze",
    15: "quinze", 16: "seize", 17: "dix-sept", 18: "dix-huit", 19: "dix-neuf", 20: "vingt",
}  # fmt: skip
EN_NUMBERS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
    9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}  # fmt: skip

# --- places (copied verbatim by the model; unseen places are held out for the test split) ----

CORE_PLACES = ("Lyon", "Marseille", "Alger")  # places-v1: present in every split
PLACES = {
    "train": (
        "Paris", "Nice", "Toulouse", "Bordeaux", "Lille", "Nantes", "Strasbourg",
        "Montpellier", "Rennes", "Oran", "Constantine", "Annaba", "Tlemcen", "Tunis",
        "Casablanca", "Rome", "Tokyo", "Madrid", "Barcelone", "Lisbonne", "Bruxelles",
        "Genève", "Londres", "Berlin", "Istanbul", "Dakar", "Montréal", "Oslo", "Osaka",
        "Aix-en-Provence", "Saint-Étienne", "Clermont-Ferrand", "New York", "Rio de Janeiro",
        "Buenos Aires", "Abu Dhabi", "Tel Aviv", "Sidi Bel Abbès", "Tizi Ouzou", "Dubaï",
    ),
    "validation": (
        "Vienne", "Prague", "Athènes", "Naples", "Ghardaïa", "Béjaïa", "Sétif", "Valence",
        "Cracovie", "Hambourg", "Amsterdam", "Budapest",
    ),
    "test": (
        "Reykjavik", "Tallinn", "Porto", "Gdansk", "Bologne", "Séville", "Tbilissi", "Batna",
        "Tamanrasset", "Ouargla", "Mulhouse", "Grenoble", "Dijon", "Limoges", "Kuala Lumpur",
        "Cape Town", "Nairobi", "Marrakech", "Amman", "Lausanne", "Bordj Bou Arréridj",
        "Saint-Denis",
    ),
}  # fmt: skip
CODES = {"Lyon": "LYS", "Marseille": "MRS", "Alger": "ALG"}
ALIASES = {"Alger": ("Algiers", "Argel"), "Lyon": ("Lyons",), "Marseille": ("Marseilles",)}

SUPPLIERS = {
    "train": (
        "SkyWays", "CloudWing", "Northstar", "Brisolis", "Calanqua", "Orvalis", "Veltrane",
        "AeroSun", "BlueJet", "Nordic Air", "Azur Express", "Sahara Wings", "Compagnie du Sud",
        "Évasion Air", "TransMed", "Zephyr", "Cedar Air",
    ),
    "validation": ("Lumina Air", "Mistral Jet", "Oasis Lines", "Aigle Royal"),
    "test": (
        "Polaris", "Vento Air", "Atlas Jet", "Kestrel", "Medina Air", "Aurora Lines",
        "Sky-Lark", "Horizon Sud", "Pacific Wings",
    ),
}  # fmt: skip

# --- reference dates (varied so that the model reads the date it is given) ---------------------

REFERENCE_DATES = {
    "train": tuple(
        date.fromisoformat(value)
        for value in (
            "2026-12-04", "2026-12-19", "2027-01-07", "2027-01-23", "2027-02-04", "2027-02-26",
            "2027-03-09", "2027-03-30", "2027-04-12", "2027-05-03", "2027-05-28", "2027-06-14",
            "2027-07-02", "2027-08-17", "2027-09-08", "2027-10-05", "2027-11-02", "2027-11-24",
            "2027-12-15", "2028-01-11",
        )
    ),
    "validation": tuple(
        date.fromisoformat(v) for v in ("2027-01-15", "2027-06-21", "2027-10-19", "2028-03-06")
    ),
    "test": tuple(
        date.fromisoformat(v)
        for v in (
            "2026-12-28", "2027-02-10", "2027-04-27", "2027-08-02", "2027-12-29",
            "2028-02-17", "2028-02-26", "2028-05-15",
        )
    ),
}  # fmt: skip
