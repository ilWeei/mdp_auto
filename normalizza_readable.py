# %% 0. IMPORT E CARICAMENTO DEL DATASET
# Eseguire le sezioni in ordine. df contiene i dati originali;
# df_clean contiene le modifiche. Il CSV non viene sovrascritto.
# Per ricominciare, rieseguire dalla sezione 0 (o dalla sezione 1).

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# DF ovvero DataFrame ovvero tipo una Table dei Database
df = pd.read_csv("./combined.csv", low_memory=False)
df_clean = df.copy()

# %% 1. COPIA DEL DATAFRAME E PULIZIA DEL TESTO

log = []

# Aggiunge una voce al log
def add_to_log(step, column, action, count=None):
    log.append({
        "passo": step,
        "colonna": column,
        "azione": action,
        "righe_toccate": count,
    })


# astype("string") = StringDtype: i mancanti restano pd.NA (non la
# stringa "nan"). strip = via spazi ai bordi; lower = minuscolo;
# regex \s+ -> " " = spazi multipli diventano uno solo.
# body_style_alternatives (testo tipo 'Coupe|Sedan', vuota al 90%)
# è inclusa per coerenza: prima era 'misto' e dava DtypeWarning.
# Include anche 'mpg' (che poi viene scomposta al passo 6).
text_columns = ["manufacturer", "model", "engine", "transmission", "drivetrain", "fuel_type", "exterior_color", "interior_color", 
    "seller_name", "body_style", "body_style_confidence", "body_style_method", "body_style_alternatives", "mpg"]

# Numero di valori distinti prima della pulizia, per il registro finale.
unique_counts_before = {}
for column in text_columns:
    unique_counts_before[column] = df[column].nunique()
for column in text_columns:
    df_clean[column] = df_clean[column].astype("string")
    df_clean[column] = df_clean[column].str.strip()
    df_clean[column] = df_clean[column].str.lower()
    df_clean[column] = df_clean[column].str.replace(r"\s+", " ", regex=True)
add_to_log("1 testo", ", ".join(text_columns),
  "astype(string) + strip + lower + spazi multipli -> singolo",
  int(len(df_clean)))

# Segnaposto che significano "dato mancante" -> pd.NA. Se restassero
# stringhe, nei groupby formerebbero un finto gruppo "unknown".
PLACEHOLDERS = ["unknown", "unspecified", "not specified", "other/uknown",
                "n/a", "na", "none", ""]
for column in ["transmission", "drivetrain", "fuel_type", "exterior_color",
            "interior_color", "seller_name"]:
    is_placeholder = df_clean[column].isin(PLACEHOLDERS)
    placeholder_count = int(is_placeholder.sum())
    df_clean[column] = df_clean[column].replace(PLACEHOLDERS, pd.NA)
    add_to_log("1 testo", column, f"segnaposto {PLACEHOLDERS} -> NA", placeholder_count)

# %% 2A. TRAZIONE (drivetrain)
# str.contains cerca un pattern in ogni riga della colonna.
# | significa "oppure"; ^ e $ indicano inizio e fine della stringa.
# na=False: i valori mancanti non corrispondono al pattern.
drivetrain_text = df_clean["drivetrain"]
is_front_wheel = drivetrain_text.str.contains(r"front[- ]wheel|^fwd$", na=False)
is_rear_wheel = drivetrain_text.str.contains(r"rear[- ]wheel|^rwd$", na=False)
is_all_wheel = drivetrain_text.str.contains(r"all[- ]wheel|four[- ]wheel|^awd$|^4wd$|^4x4$", na=False)

# Partiamo da una colonna vuota: le descrizioni non riconosciute
# (es. 2wd o 4x2) rimangono mancanti.
df_clean["drivetrain"] = pd.Series(pd.NA, index=df_clean.index, dtype="string")
df_clean.loc[is_front_wheel, "drivetrain"] = "front-wheel drive"
df_clean.loc[is_rear_wheel, "drivetrain"] = "rear-wheel drive"
df_clean.loc[is_all_wheel, "drivetrain"] = "4wd/awd"
add_to_log("2 sinonimi", "drivetrain",
  f"{unique_counts_before['drivetrain']} varianti (case-sensitive) -> 3 categorie "
  "(front-wheel drive / rear-wheel drive / 4wd/awd); 4x2, 2wd e valori "
  "'engine: ...' -> NA", None)

# %% 2B. CAMBIO (transmission)
# Un valore è "automatica" se contiene una di queste tracce. Comprende
# CVT, doppia frizione, monomarcia delle elettriche e sigle storiche
# (700r4, 4l60e, turbo 350...).
AUTO_PAT = (r"auto|auomatic|a/t|^a$|cvt|continuously|variable|ivt|dct|dsg|dft|"
            r"double[- ]clutch|dual[- ]clutch|pdk|smg|tiptronic|shiftronic|"
            r"steptronic|geartronic|^select$|single[- ]speed|1-speed|"
            r"hydra-?matic|power ?glide|turbo (?:350|400|hydro)|700r4|4l60e|"
            r"200-4r|eflite|e-?cvt")
MANUAL_PAT = r"manual|m/t|^m$|stick"

# Calcoliamo entrambe le condizioni prima di modificare la colonna.
transmission_text = df_clean["transmission"]
is_manual = transmission_text.str.contains(MANUAL_PAT, na=False)
is_automatic = transmission_text.str.contains(AUTO_PAT, na=False)

df_clean["transmission"] = pd.Series(pd.NA, index=df_clean.index, dtype="string")
df_clean.loc[is_manual, "transmission"] = "manual"
# Se entrambe le condizioni sono vere, automatica ha la precedenza.
df_clean.loc[is_automatic, "transmission"] = "automatic"
add_to_log("2 sinonimi", "transmission",
  f"{unique_counts_before['transmission']} varianti -> automatic/manual/NA "
  "(prima 'manuale', poi 'automatica' che sovrascrive)",
  int(df_clean["transmission"].notna().sum()))

# %% 2C. CARBURANTE (fuel_type)
# Dizionario ESPLICITO: .map() mette NA a tutto ciò che non è elencato,
# quindi nessuna variante sconosciuta passa inosservata.
MAP_FUEL = {
    # gasoline
    "gasoline": "gasoline", 
    "gasoline fuel": "gasoline", 
    "gas": "gasoline",
    "g": "gasoline", 
    "regular unleaded": "gasoline",
    "premium unleaded": "gasoline", 
    "premium": "gasoline",
    "premium (required)": "gasoline",

    # hybrid (include mild hybrid)
    "hybrid": "hybrid", "hybrid fuel": "hybrid",
    "gasoline/mild electric hybrid": "hybrid", "gas/electric hybrid": "hybrid",

    # "b": codice presente solo nelle Toyota 2017-2023; ~78% dei casi ha
    # hybrid/prime/prius nel modello e gli altri (Sienna, Venza recenti)
    # sono ibridi. INFERENZA del codice originale, non un dato certo.
    "b": "hybrid",

    # plug-in hybrid
    "plug-in hybrid": "plug-in hybrid", "plug-in hybrid/gas": "plug-in hybrid",
    "plug-in electric/gas": "plug-in hybrid", "phev": "plug-in hybrid",

    # electric
    "electric": "electric", "electric fuel system": "electric",

    # diesel (biodiesel incluso)
    "diesel": "diesel", "diesel fuel": "diesel",
    "biodiesel": "diesel", "bio diesel": "diesel",

    # flex-fuel: sono quelle auto che possono usare vari tipi di carburante
    "e85 flex fuel": "flex-fuel", "flexible fuel": "flex-fuel",
    "flex fuel": "flex-fuel", "flex fuel capability": "flex-fuel",
    "e85 fl": "flex-fuel", "bi-fuel": "flex-fuel",

    # altri
    "compressed natural gas": "natural gas", "natural gas": "natural gas",
    "hydrogen fuel cell": "hydrogen",

    # errori / non classificabili -> NA
    "gaseous": pd.NA, "other": pd.NA, "automatic": pd.NA, 
}

# map sostituisce ogni valore con quello associato nel dizionario.
# I valori non presenti nel dizionario diventano mancanti.
fuel_na_before = int(df_clean["fuel_type"].isna().sum())
df_clean["fuel_type"] = df_clean["fuel_type"].map(MAP_FUEL)
df_clean["fuel_type"] = df_clean["fuel_type"].astype("string")
add_to_log("2 sinonimi", "fuel_type",
  f"{unique_counts_before['fuel_type']} varianti -> categorie italiane via "
  "dizionario MAP_FUEL ('b' -> hybrid: inferenza; flex-fuel separata "
  "da gasoline; gaseous/other/bi-fuel -> NA)",
  int(df_clean["fuel_type"].notna().sum()))
add_to_log("2 sinonimi", "fuel_type",
  "NA prima -> dopo (la differenza sono varianti non classificabili)",
  f"{fuel_na_before} -> {int(df_clean['fuel_type'].isna().sum())}")

# %% 2D. CARROZZERIA (body_style)
mpv_count = int((df_clean["body_style"] == "mpv").sum())
df_clean["body_style"] = df_clean["body_style"].replace({"mpv": "minivan"})
unavailable_count = int((df_clean["body_style_confidence"] == "unavailable").sum())
df_clean["body_style_confidence"] = df_clean["body_style_confidence"].replace(
    {"unavailable": pd.NA})
add_to_log("2 sinonimi", "body_style", "'mpv' -> 'minivan'", mpv_count)
add_to_log("2 sinonimi", "body_style_confidence", "'unavailable' -> NA", unavailable_count)
# body_style_method: campo di tracciamento, lasciato com'è.

# %% 3A. COLORI
# Le descrizioni rimangono in exterior_color e interior_color (già pulite
# nella sezione 1). Le famiglie vanno in due nuove colonne.
# Strategia: 
# 1) la prima parola-colore "base" più a sinistra decide la
# famiglia ("black sapphire metallic" -> black; "diesel gray / black" -> gray);
# 2) se non ce n'è, usa un lessico secondario ("ebony", "onyx", "graphite"...);
# 3) altrimenti "other" (es. "area 51"). "go mango!" è orange.
COLOR_BASIC = ["black", "white", "gray", "grey", "silver", "blue", "red",
               "green", "brown", "beige", "tan", "orange", "yellow", "gold",
               "purple", "burgundy", "maroon", "bronze", "copper", "teal"]
COLOR_BASIC_MAP = {"grey": "gray", "burgundy": "red", "maroon": "red",
                   "tan": "beige", "bronze": "brown", "copper": "orange",
                   "teal": "blue"}
COLOR_SECONDARY = {
    "black": ["ebony", "onyx", "jet", "midnight", "shadow", "obsidian",
              "noir", "raven", "carbon", "nero", "ink", "twilight", "caviar"],
    "white": ["ivory", "alabaster", "pearl", "snow", "frost", "cream",
              "arctic", "glacier", "blanc", "chalk", "polar", "oyster",
              "powder", "moonstone", "cirrus"],
    "gray": ["graphite", "charcoal", "granite", "steel", "slate", "gun",
             "titanium", "pewter", "ash", "galvanized", "magnetic",
             "platinum", "cement", "stone", "sterling", "iron", "mercury",
             "nickel", "smoke", "gunmetal", "anthracite", "lunar rock",
             "tungsten", "graystone", "shale", "alloy", "boulder", "stormy",
             "dark sky", "rhino", "moon dust"],
    "silver": ["quicksilver", "billet", "ice", "chrome", "iridium",
               "polished metal", "metal"],
    "blue": ["navy", "sapphire", "cobalt", "azure", "indigo", "denim",
             "ocean", "aqua", "cyan", "blueprint", "bluestone", "celestite"],
    "red": ["ruby", "crimson", "scarlet", "cherry", "garnet", "rosso",
            "cardinal", "wine", "candy", "torred", "redline", "snazzberry",
            "cinnabar"],
    "beige": ["sand", "wheat", "parchment", "cashmere", "almond", "mocha",
              "latte", "macchiato", "cappuccino", "sandstone", "dune",
              "cognac", "saddle", "camel", "blond", "caramel", "champagne",
              "linen", "oat", "bisque", "taupe", "ecru", "flaxen", "birch",
              "maple", "nutmeg", "neutral", "tartufo", "sepia", "brandy"],
    "green": ["emerald", "olive", "forest", "lime", "jade", "sage",
              "verde", "moss"],
    "orange": ["tangerine", "amber", "sunset", "mango"],
    "yellow": ["lemon", "sun", "canary"],
    "brown": ["chocolate", "espresso", "walnut", "java", "cocoa", "coffee",
              "chestnut", "mahogany", "umber"],
    "purple": ["violet", "amethyst", "plum", "lavender"],
}

# Costruiamo i pattern di ricerca. Esempio: \b(red|blue)\b.
# \b indica un confine di parola: "red" non corrisponde a "redwood".
# re.compile prepara un pattern riutilizzabile per le ricerche successive.
basic_alternatives = "|".join(COLOR_BASIC)
basic_pattern = r"\b(" + basic_alternatives + r")\b"
basic_color_regex = re.compile(basic_pattern)

secondary_color_regexes = {}
for family, color_names in COLOR_SECONDARY.items():
    alternatives = "|".join(color_names)
    pattern = r"\b(" + alternatives + r")\b"
    secondary_color_regexes[family] = re.compile(pattern)

# Classifichiamo ogni descrizione distinta una sola volta, invece di
# ripetere la stessa ricerca per tutte le righe del dataset.
for column in ["exterior_color", "interior_color"]:
    non_missing_colors = df_clean[column].dropna()
    unique_colors = non_missing_colors.unique()
    color_mapping = {}

    for color_description in unique_colors:
        # 1. Cerca il primo colore base da sinistra.
        basic_match = basic_color_regex.search(color_description)
        if basic_match is not None:
            basic_color = basic_match.group(1)
            # get restituisce il colore stesso se non esiste un sinonimo.
            color_mapping[color_description] = COLOR_BASIC_MAP.get(
                basic_color, basic_color
            )
            continue  # Passa alla prossima descrizione.

        # 2. Se non esiste un colore base, cerca il termine secondario
        # più a sinistra. A parità di posizione, vince la prima famiglia
        # nell'ordine del dizionario.
        selected_family = "other"
        earliest_position = len(color_description) + 1

        for family, color_regex in secondary_color_regexes.items():
            secondary_match = color_regex.search(color_description)
            if secondary_match is None:
                continue

            match_position = secondary_match.start()
            if match_position < earliest_position:
                selected_family = family
                earliest_position = match_position

        # 3. Se non è stato trovato nulla, selected_family è ancora "other".
        color_mapping[color_description] = selected_family

    # Applica il dizionario a tutte le righe della colonna in un colpo solo.
    group_column = column + "_group"
    df_clean[group_column] = df_clean[column].map(color_mapping)
    df_clean[group_column] = df_clean[group_column].astype("string")
    add_to_log("3 colori", group_column,
        "nuova colonna: famiglia cromatica (black/white/gray/silver/blue/"
        "red/green/brown/beige/orange/yellow/gold/purple/other)",
        int(df_clean[group_column].notna().sum()))

# %% 3B. NOMI DEI VENDITORI (seller_name)
# Costruiamo un dizionario da nome originale a nome pulito.
non_missing_sellers = df_clean["seller_name"].dropna()
unique_sellers = non_missing_sellers.unique()
seller_mapping = {}

for seller_name in unique_sellers:
    # Separa lettere e accenti, poi conserva solo caratteri ASCII.
    clean_name = unicodedata.normalize("NFKD", seller_name)
    ascii_name = clean_name.encode("ascii", "ignore")
    clean_name = ascii_name.decode("ascii")

    # Sostituisce &, elimina la punteggiatura (eccetto _ e -),
    # riduce gli spazi consecutivi e rimuove quelli ai bordi.
    clean_name = clean_name.replace("&", " and ")
    clean_name = re.sub(r"[^\w\s-]", " ", clean_name)
    clean_name = re.sub(r"\s+", " ", clean_name)
    clean_name = clean_name.strip()
    seller_mapping[seller_name] = clean_name

df_clean["seller_name"] = df_clean["seller_name"].map(seller_mapping)
df_clean["seller_name"] = df_clean["seller_name"].astype("string")
add_to_log("3 seller", "seller_name",
  f"normalizzato: {unique_counts_before['seller_name']} valori unici raw -> "
  f"{df_clean['seller_name'].nunique()}", None)

# %% 4. COERENZA TRA CARBURANTE E MOTORE
# Se fuel_type manca e engine è esattamente "electric", assegniamo
# "electric" seguendo la regola del codice originale.
fuel_is_missing = df_clean["fuel_type"].isna()
engine_is_electric = df_clean["engine"] == "electric"
fill_electric_fuel = fuel_is_missing & engine_is_electric
df_clean.loc[fill_electric_fuel, "fuel_type"] = "electric"
add_to_log("4 coerenza", "fuel_type",
  "NA -> 'electric' quando engine == 'electric' (inferenza certa)",
  int(fill_electric_fuel.sum()))

# %% 5. NUMERICHE: CONVERSIONE, RATING E PREZZI
# to_numeric(errors="coerce"): ciò che non è un numero diventa NaN
# invece di dare errore. Oggi le colonne arrivano già numeriche: è
# una protezione per file futuri sporchi.
numeric_columns = ["year", "mileage", "price", "price_drop",
                "seller_rating", "driver_rating", "driver_reviews_num"]
for column in numeric_columns:
    df_clean[column] = pd.to_numeric(df_clean[column], errors="coerce")

# Rating: la scala è 1-5. Fuori scala -> NaN (nel CSV attuale: 0 casi).
for column in ["seller_rating", "driver_rating"]:
    invalid_rating = (df_clean[column] < 1) | (df_clean[column] > 5)
    df_clean.loc[invalid_rating, column] = np.nan
    add_to_log("5 numeriche", column, "fuori scala 1-5 -> NaN", int(invalid_rating.sum()))

# PREZZO: dopo la conversione numerica, nessun valore viene corretto.
# Segnaliamo soltanto i prezzi sopra la soglia.
PRICE_SUSPECT_ABOVE = 500_000
df_clean["flag_price_suspect"] = (df_clean["price"] > PRICE_SUSPECT_ABOVE).fillna(False)
add_to_log("5 numeriche", "flag_price_suspect",
  f"nuova colonna bool: price > {PRICE_SUSPECT_ABOVE:,} (spesso vere "
  "hypercar, ma includono anche errori di digitazione e segnaposto): "
  "valori NON modificati", int(df_clean["flag_price_suspect"].sum()))

# PRICE_DROP: NON ci sono né zeri né negativi nel CSV e il 46% è NaN
# -> il NaN significa quasi certamente "nessun ribasso" (INFERENZA).
# Non lo trasformiamo in 0: aggiungiamo has_price_drop.
df_clean["has_price_drop"] = df_clean["price_drop"].notna()
add_to_log("5 numeriche", "has_price_drop",
  "nuova colonna bool: price_drop presente (NaN lasciato com'è nella "
  "colonna originale)", int(df_clean["has_price_drop"].sum()))
df_clean["flag_price_drop_suspect"] = (df_clean["price_drop"] > df_clean["price"]).fillna(False)
add_to_log("5 numeriche", "flag_price_drop_suspect",
  "nuova colonna bool: ribasso > prezzo attuale (valori NON "
  "modificati)", int(df_clean["flag_price_drop_suspect"].sum()))

# %% 6A. BOOLEANI 0/1
# 0/1 -> boolean SOVRASCRIVENDO la colonna originale (nessuna colonna
# "_bool" in più: l'informazione sarebbe duplicata). dtype "boolean"
# (con la b minuscola = nullable): True / False / <NA>. Il mancante
# NON diventa False ("non so" != "no"). Valori diversi da 0/1 -> NA
# (nel CSV: 0 casi). Gli originali 0.0/1.0/NaN restano in `df`.
for column in ["accidents_or_damage", "one_owner", "personal_use_only"]:
    numeric_values = pd.to_numeric(df_clean[column], errors="coerce")
    valid_boolean = numeric_values.isin([0, 1])
    # where mantiene i valori validi e mette NaN negli altri.
    numeric_values = numeric_values.where(valid_boolean)
    df_clean[column] = numeric_values.astype("boolean")
add_to_log("6 bool", "accidents_or_damage / one_owner / personal_use_only",
  "0.0/1.0/NaN -> boolean (True/False/NA), colonna originale "
  "SOVRASCRITTA", None)

# %% 6B. CONSUMI (MPG)
# MPG "città-autostrada": la regex ammette spazi e decimali.
# Se il pattern non corrisponde, entrambi i valori sono mancanti.
# Forziamo float64 su entrambe le colonne.
# Due gruppi tra parentesi: il numero prima e quello dopo il trattino.
# Esempio: "39-38" produce le due colonne 0 (39) e 1 (38).
mpg_pattern = r"^\s*(\d+\.?\d*)\s*-\s*(\d+\.?\d*)"
mpg_parts = df_clean["mpg"].str.extract(mpg_pattern)
mpg_parts.columns = ["city", "highway"]

df_clean["mpg_city"] = pd.to_numeric(mpg_parts["city"], errors="coerce")
df_clean["mpg_city"] = df_clean["mpg_city"].astype("float64")
df_clean["mpg_highway"] = pd.to_numeric(mpg_parts["highway"], errors="coerce")
df_clean["mpg_highway"] = df_clean["mpg_highway"].astype("float64")
# Segnaposto: nel CSV ~10.000 righe hanno '0-0', '17-0', '0-255'.
# 0 mpg non esiste e 255 è una sentinella. Sopra 200 non si scende
# mai (le elettriche arrivano a ~140 mpge). Senza questa pulizia, la
# media di '17-0' sarebbe 8,5: falsa ma plausibile.
invalid_mpg_count = 0
for column in ["mpg_city", "mpg_highway"]:
    invalid_mpg = (df_clean[column] <= 0) | (df_clean[column] > 200)
    invalid_mpg_count += int(invalid_mpg.sum())
    df_clean.loc[invalid_mpg, column] = np.nan
# media riga per riga; con un solo valore disponibile coincide con quel
# valore (skipna), con nessuno è NaN. Non pesa il mix città/strada.
df_clean["mpg_avg"] = df_clean[["mpg_city", "mpg_highway"]].mean(axis=1, skipna=True)
add_to_log("6 mpg", "mpg_city / mpg_highway / mpg_avg",
  "nuove colonne float64 dalla stringa 'mpg'; valori <=0 o >200 -> NaN",
  invalid_mpg_count)
# Le colonne mpg_city e mpg_highway sostituiscono la stringa 'mpg'
# (i valori non validi diventano NaN): eliminiamo 'mpg' da df_clean.
# Il testo originale resta consultabile in `df["mpg"]`.
df_clean = df_clean.drop(columns="mpg")
add_to_log("6 mpg", "mpg", "colonna ELIMINATA (ridondante con mpg_city/mpg_highway)",
  None)

# %% 6C. QUALITÀ DEI DATI
# Conteggio specifiche tecniche mancanti (0-4): utile per filtrare
# annunci poveri di informazioni o come feature.
spec_columns = ["engine", "transmission", "drivetrain", "fuel_type"]
missing_specs = df_clean[spec_columns].isna()
df_clean["missing_specs_count"] = missing_specs.sum(axis=1)
add_to_log("6 qualità", "missing_specs_count",
  "nuova colonna: quanti tra engine/transmission/drivetrain/fuel_type "
  "sono NA (0-4)", None)

# %% 7A. CATEGORY
# Memorizza ogni testo una volta + un codice intero per riga: meno
# RAM (nel tuo CSV ~850 MB -> ~250 MB) e groupby più rapidi. I NA
# restano NA (codice -1, non sono una categoria). seller_name è
# esclusa: ~18k valori su 762k righe, guadagno scarso.
# ATTENZIONE: usa groupby(..., observed=True); dopo un filtro usa
# .cat.remove_unused_categories(); per assegnare un valore nuovo
# serve prima .cat.add_categories().
category_columns = ["manufacturer", "model", "engine", "transmission",
            "drivetrain", "fuel_type", "exterior_color", "interior_color",
            "body_style", "body_style_confidence", "body_style_method",
            "exterior_color_group", "interior_color_group"]
for column in category_columns:
    df_clean[column] = df_clean[column].astype("category")
add_to_log("7 category", ", ".join(category_columns), "dtype category", None)

# %% 7B. CONVERSIONE UNITÀ DI MISURA E VALUTA

# Nota 1: conversione da miglia a chilometri
df_clean["mileage_km"] = df_clean["mileage"] * 1.609344

# Nota 2: conversione da MPG (USA) a km/l
for column in ["city", "highway", "avg"]:
    df_clean[f"km_l_{column}"] = df_clean[f"mpg_{column}"] * 0.425144

# Nota 3: conversione da USD a EUR
USD_TO_EUR = 0.9243

df_clean["price_eur"] = df_clean["price"] * USD_TO_EUR
df_clean["price_drop_eur"] = df_clean["price_drop"] * USD_TO_EUR

add_to_log("7B conversioni", "mileage_km",
           "Conversione miglia -> km", None)

add_to_log("7B conversioni", "km_l_city / km_l_highway / km_l_avg",
           "Conversione mpg -> km/l", None)

add_to_log("7B conversioni", "price_eur / price_drop_eur",
           f"Conversione USD -> EUR (tasso {USD_TO_EUR})", None)

# %% 8. REGISTRO MODIFICHE
changelog = pd.DataFrame(log)
df_clean.attrs["changelog"] = changelog
with pd.option_context("display.max_colwidth", 110, "display.width", 250):
    print(changelog.to_string(index=False))
print(f"\nFatto: {df_clean.shape[0]:,} righe (nessuna eliminata), "
      f"{df_clean.shape[1]} colonne (originali: {df.shape[1]}).")


# %% 9. CONFRONTO PRIMA / DOPO (facoltativo)

def mapping_table(df_raw, df_clean, col):
    """Conta le coppie di valori originali e normalizzati per una colonna."""
    original_values = df_raw[col].astype("string")
    cleaned_values = df_clean[col].astype("string")

    comparison = pd.DataFrame({"prima": original_values, "dopo": cleaned_values})
    comparison = comparison.fillna("<NA>")
    counts = comparison.value_counts()
    counts = counts.rename("righe")
    comparison = counts.reset_index()
    comparison = comparison.sort_values(
        ["dopo", "righe"], ascending=[True, False], ignore_index=True
    )
    return comparison


# Esempi da eseguire quando serve:
# print(mapping_table(df, df_clean, "fuel_type"))
# print(df_clean["transmission"].value_counts(dropna=False))
# print(df_clean.head())
