"""
Fonctions partagées par tous les notebooks du projet.

Pourquoi un fichier commun ?
La consigne demande de comparer le modèle de base et le modèle enrichi
« toutes choses égales par ailleurs » : même nettoyage, même découpage,
même algorithme, même métrique.
En mettant tout cela ici, chaque notebook appelle EXACTEMENT le même code :
seules les variables changent d'un modèle à l'autre.

Le scénario de prédiction (notebook 01, étape 4)
On prédit la note d'un jeu DÉJÀ CONNU sur BoardGameGeek en février 2021
(au moins 500 votes), à partir de ce qui décrit le jeu : les colonnes Kaggle
et ce qu'en disait le web À LA MÊME DATE (articles Wikipedia datés, notebook 02).
Une exception : Wikidata, qui relie les jeux à leur article et donne une partie des
auteurs et des éditeurs, date de décembre 2026 (limite mesurée au 04b, étape 5).
Les colonnes qui mesurent le succès du jeu (rang, nombre de votes, de
possesseurs) restent exclues.

Le protocole suit le cours de Data Science (MLSMM2151, chapitres 4 à 8) :
- trois blocs : entraînement (apprendre), validation (comparer UNE fois les
  modèles retenus), test (fermé à clé, ouvert UNE fois à la fin) ;
- le découpage se fait PAR GROUPES : les rééditions et variantes d'un même jeu
  restent dans le même bloc (ch. 6, notebook 3 : « demandez-vous ce qui relie
  vos lignes entre elles ») ;
- une référence naïve (la médiane) avant tout modèle ;
- la validation croisée par groupes (GroupKFold), annoncée avec sa moyenne ET
  son écart-type ; c'est elle qui sert à choisir les réglages ;
- tout ce qui apprend quelque chose des données est DANS le pipeline
  (ch. 7.4 et 8.3) : médianes, mise à l'échelle, liste des mécaniques,
  vocabulaire TF-IDF, axes de la PCA... ;
- un écart plus petit que la dispersion n'est pas une amélioration (ch. 4.8).

Le modèle de base suit l'ordre conseillé au chapitre 6 du cours : la baseline
(la médiane), un modèle linéaire (simple et lisible), puis XGBoost (le meilleur
modèle tabulaire). M0 est la régression linéaire. Random Forest et XGBoost sont
mesurés seulement au notebook 01 (étape 9) : ils se trompent moins, mais on veut
savoir ce que le web apporte, pas trouver le meilleur algorithme. Les modèles
enrichis (M1 à M4) sont donc linéaires eux aussi (régression linéaire ou Ridge), et
chacun est comparé à une référence du MÊME type.

Deux interfaces coexistent :
- la nouvelle (creer_preparation, creer_pipeline, entrainer_et_valider avec
  `groupes`) : un seul pipeline qui part de la table brute. Tous les modèles
  l'utilisent (notebooks 01, 03a, 03b, 03c, 04b, 04c et 05) ;
- l'ancienne (creer_modele, BaselineFeatures, preparer_m0, ajouter_variables) :
  plus aucun modèle ne l'utilise. Seul le 02b appelle encore preparer_m0, pour
  relire les jeux d'entraînement. Voir la note en bas de fichier.
"""

import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error  # scikit-learn >= 1.4
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, cross_val_predict,
                                     cross_validate)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# --------------------------------------------------------------------------
# Constantes du protocole (à ne JAMAIS changer entre modèle de base et enrichi)
# --------------------------------------------------------------------------
SEED = 42                 # graine aléatoire : tout le monde obtient les mêmes chiffres
PART_TEST = 0.20          # 20 % des groupes de jeux : le test, fermé à clé
PART_VALIDATION = 0.20    # 20 % du reste : la validation (environ 16 % du total)
N_BLOCS = 5               # validation croisée à 5 blocs sur l'entraînement
MIN_RATINGS = 500         # population : jeux notés par au moins 500 utilisateurs
MIN_MECHANIC_COUNT = 20   # une mécanique doit apparaître dans >= 20 jeux d'entraînement
FICHIER_SPLIT = "split.csv"

# Écart-type des 5 scores de la validation croisée. Le cours calcule `erreurs.std()`
# (NumPy, ddof=0). Avec 5 blocs seulement, l'écart-type corrigé (ddof=1) est 12 %
# plus grand : le seuil de bruit est un peu plus prudent. Remettre 0 pour suivre
# exactement la convention des notebooks du cours.
DDOF_ECART_TYPE = 1

# Règles fixes testées au notebook 01 (étapes 5 et 8) : gardées seulement si la
# validation croisée le justifie. Ce sont des règles écrites à l'avance, jeu par
# jeu, qui n'apprennent rien des données : elles peuvent être appliquées avant
# le pipeline (cours DS, ch. 7.4).
ANNEE_MIN = 1900          # « année bornée » : les jeux antiques ramenés à 1900
JOUEURS_MAX = 20          # « joueurs bornés » : au-delà de 20 joueurs, c'est un jeu de groupe

TARGET = "rating_average"

# Métrique principale : la MAE (erreur absolue moyenne), choisie AVANT le modèle.
# Elle se lit dans l'unité de la cible (« on se trompe de 0,3 point de note »).
# La RMSE et le R² sont donnés à côté, jamais à sa place.
SCORING = "neg_mean_absolute_error"

# L'algorithme de M0 : une régression linéaire (lisible). "random_forest" et "xgboost" ne
# servent qu'à la comparaison du notebook 01 (étape 9)
MODELE = "regression_lineaire"

# Colonnes retirées : elles découlent des votes des membres de BGG
LEAKY_COLUMNS = [
    "bgg_rank",      # calculé à partir des notes : c'est presque la cible (fuite)
    "users_rated",   # popularité sur le site : mesure le succès, pas le jeu
    "owned_users",   # idem
]

# Les six colonnes numériques du fichier Kaggle
NUMERIC_FEATURES = [
    "year_published",
    "min_players",
    "max_players",
    "play_time",
    "min_age",
    "complexity_average",
]

# Colonnes numériques de M0 avant les variantes testées au notebook 01 :
# les six colonnes Kaggle, le nombre de mécaniques, et deux colonnes 0/1 qui disent
# quand les mécaniques ou les domaines sont inconnus (au lieu d'inventer « aucun »).
COLONNES_M0 = NUMERIC_FEATURES + ["n_mechanics", "mecaniques_inconnues", "domaines_inconnus"]


# --------------------------------------------------------------------------
# 1. Nettoyage
# --------------------------------------------------------------------------
# Trois noms de mécaniques BoardGameGeek contiennent eux-mêmes une virgule. Dans le
# fichier Kaggle de février 2021, deux sont écrits sans virgule (« Deck Bag and Pool
# Building », « I Cut You Choose ») ; le troisième garde la sienne : « Worker Placement,
# Different Worker Types » (52 jeux). Couper sur toutes les virgules en ferait
# « Worker Placement » (que ces jeux ont déjà) et « Different Worker Types ». On protège
# ces noms avant de couper ; garder les trois
# protège aussi une autre version du fichier qui aurait gardé les virgules.
NOMS_AVEC_VIRGULE = [
    "Deck, Bag, and Pool Building",
    "I Cut, You Choose",
    "Worker Placement, Different Worker Types",
]


def split_list(text):
    """'Dice Rolling, Hand Management' -> ['Dice Rolling', 'Hand Management']

    Les noms de NOMS_AVEC_VIRGULE restent entiers :
    'Worker Placement, Worker Placement, Different Worker Types'
        -> ['Worker Placement', 'Worker Placement, Different Worker Types']
    """
    text = str(text)
    for nom in NOMS_AVEC_VIRGULE:
        # la virgule du nom est remplacée par un caractère invisible le temps du découpage
        text = text.replace(nom, nom.replace(",", "\x1f"))
    return [item.strip().replace("\x1f", ",") for item in text.split(",") if item.strip()]


def clean(df):
    """Nettoie le jeu de données brut et renvoie une copie propre."""
    df = df.copy()

    # Noms de colonnes en snake_case : "Rating Average" -> "rating_average"
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Sans ID, impossible de relier le jeu au web : on le retire
    df = df.dropna(subset=["id"])
    df["id"] = df["id"].astype(int)

    # Un même ID présent deux fois : on garde la première ligne
    df = df.drop_duplicates(subset="id", keep="first")

    # Manquants déguisés : dans ce fichier, 0 veut dire « inconnu ».
    # Un jeu ne dure pas 0 minute et ne se joue pas à 0 joueur ; l'année 0 n'existe
    # pas (on passe de -1 à 1) : sur BoardGameGeek, elle veut dire « année inconnue ».
    for col in ["year_published", "min_players", "max_players", "play_time", "min_age",
                "complexity_average"]:
        df[col] = df[col].replace(0, np.nan)

    # Mécaniques et domaines inconnus : on le DIT avec une colonne 0/1, au lieu de
    # les transformer en « aucune mécanique » (cours DS, ch. 3 : « Une conversion ne
    # doit jamais inventer d'information »).
    for col, indicateur in [("mechanics", "mecaniques_inconnues"), ("domains", "domaines_inconnus")]:
        inconnu = df[col].isna() | (df[col].fillna("").astype(str).str.strip() == "")
        df[indicateur] = inconnu.astype(int)
        df[col] = df[col].fillna("").astype(str)   # texte vide : aucune colonne mécanique à 1

    # Nombre de mécaniques : manquant (et non 0) quand on ne les connaît pas
    df["n_mechanics"] = df["mechanics"].map(lambda t: len(split_list(t))).astype(float)
    df.loc[df["mecaniques_inconnues"] == 1, "n_mechanics"] = np.nan

    # Variantes testées au notebook 01 (règles fixes, jeu par jeu)
    df["jeu_ancien"] = (df["year_published"] < ANNEE_MIN).astype(int)
    df["annee_bornee"] = df["year_published"].clip(lower=ANNEE_MIN)
    df["duree_log"] = np.log1p(df["play_time"])
    df["joueurs_max_bornes"] = df["max_players"].clip(upper=JOUEURS_MAX)

    return df.reset_index(drop=True)


def select_population(df, min_ratings=MIN_RATINGS):
    """Garde les jeux notés par au moins `min_ratings` utilisateurs.

    Une moyenne calculée sur 30 votes est très bruitée, une moyenne sur 500
    votes est fiable. `users_rated` sert ici à CHOISIR les jeux, pas comme
    variable du modèle. C'est aussi un biais de survie (notebook 01, étape 5) :
    les conclusions ne valent que pour des jeux déjà établis.
    """
    return df[df["users_rated"] >= min_ratings].reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Groupes de jeux (rééditions, variantes) et découpage en trois blocs
# --------------------------------------------------------------------------
MOTS_D_EDITION = re.compile(
    r"\b(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|revised|deluxe|"
    r"anniversary|collector'?s|definitive|ultimate|special|new)\s+edition\b|\bdeluxe\b|\bbig box\b",
    flags=re.IGNORECASE,
)


def cle_de_famille(nom):
    """Clé de « famille » d'un jeu, tirée de son nom seulement.

    'Brass: Birmingham'                  -> 'brass'
    'Twilight Imperium (Fourth Edition)' -> 'twilight imperium'
    'Vinhos Deluxe Edition'              -> 'vinhos'
    'The Castles of Burgundy'            -> 'castles of burgundy'
    """
    texte = unicodedata.normalize("NFKD", str(nom))
    texte = "".join(c for c in texte if not unicodedata.combining(c)).lower()   # é -> e
    texte = re.sub(r"\(.*?\)", " ", texte)              # (Second Edition), (2012)...
    texte = re.split(r":|\s[-–—]\s", texte)[0]          # ce qui précède « : » ou « - »
    texte = MOTS_D_EDITION.sub(" ", texte)
    texte = re.sub(r"[^\w]+", " ", texte).strip()
    texte = re.sub(r"^(?:the|a|an)\s+", "", texte)
    return texte or str(nom).lower().strip()


def groupes_de_jeux(df, titres_wiki=None):
    """Un nom de groupe par jeu : les jeux d'une même famille ont le même groupe.

    Deux règles, écrites à l'avance, qui n'utilisent jamais la note :
    1. même clé de famille (cle_de_famille) : 'Brass: Birmingham' et 'Brass: Lancashire' ;
    2. une clé qui commence par la clé d'un AUTRE jeu de la population, d'au moins
       4 caractères : 'Munchkin Cthulhu' rejoint 'Munchkin', 'Pandemic Legacy' rejoint
       'Pandemic', '7 Wonders Duel' rejoint '7 Wonders'.
    Si `titres_wiki` est donné (une valeur par ligne de df, NaN si pas d'article), deux
    jeux reliés au même article Wikipedia sont aussi mis dans le même groupe : c'est le
    cas des rééditions qui partagent un texte (notebook 02b, étape 4).
    """
    cles = df["name"].map(cle_de_famille)
    connues = set(cles)

    def racine(cle):
        mots = cle.split()
        for n in range(1, len(mots)):
            debut = " ".join(mots[:n])
            if len(debut) >= 4 and debut in connues:
                return debut
        return cle

    familles = cles.map(racine)

    if titres_wiki is not None:
        # Union de familles qui partagent un article : on garde pour chaque groupe
        # le nom de famille le plus petit dans l'ordre alphabétique
        parent = {f: f for f in familles.unique()}

        def trouver(f):
            while parent[f] != f:
                f = parent[f]
            return f

        titres = pd.Series(np.asarray(titres_wiki, dtype=object), index=df.index)
        for _, membres in familles.groupby(titres).groups.items():
            racines = sorted({trouver(f) for f in familles.loc[membres]})
            for autre in racines[1:]:
                parent[autre] = racines[0]
        familles = familles.map(trouver)

    return familles.rename("groupe")


def fusionner_groupes(ids, groupes, paires):
    """Réunit dans un même groupe les jeux de chaque paire (id_a, id_b).

    Sert à compléter les groupes avec ce que le nom ne voit pas, par exemple deux jeux
    dont les textes sont presque identiques (notebook 02b, fichier textes_proches.csv).
    `ids` et `groupes` : une valeur par jeu. Le groupe fusionné prend le nom le plus
    petit dans l'ordre alphabétique. Renvoie une Series alignée sur `groupes`.
    """
    ids = list(ids)
    groupes = pd.Series(np.asarray(groupes, dtype=object), index=getattr(groupes, "index", None),
                        name="groupe").astype(str)
    groupe_de = dict(zip(ids, groupes))
    parent = {g: g for g in groupes.unique()}

    def trouver(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for a, b in paires:
        if a in groupe_de and b in groupe_de:
            ra, rb = trouver(groupe_de[a]), trouver(groupe_de[b])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return groupes.map(trouver)


def verifier_split(split, df, groupes, path="split.csv"):
    """Vérifie qu'un découpage relu sur le disque correspond à la population et aux
    groupes actuels. Lève une erreur claire sinon (au lieu de continuer en silence)."""
    if "groupe" not in split.columns:
        raise ValueError(
            f"{path} contient l'ancien découpage, tiré jeu par jeu sans groupes. Le protocole "
            "a changé : les rééditions d'un même jeu doivent rester dans le même bloc. Renommez "
            "ce fichier (par exemple en split_ancien_aleatoire.csv) pour le garder, puis relancez "
            "le notebook 01 : il créera le nouveau découpage. Relancez ensuite les autres notebooks."
        )
    if set(split["id"]) != set(df["id"]):
        raise ValueError(
            f"{path} ne contient pas les mêmes jeux que la population actuelle "
            f"({len(split)} jeux dans le fichier, {len(df)} dans la population). Le nettoyage ou "
            "MIN_RATINGS a changé : renommez l'ancien fichier et relancez le notebook 01."
        )
    attendu = pd.Series(np.asarray(groupes, dtype=object), index=df["id"].to_numpy()).astype(str)
    lu = split.set_index("id")["groupe"].astype(str).reindex(attendu.index)
    if not (lu == attendu).all():
        raise ValueError(
            f"Les groupes de {path} ne sont plus ceux calculés par bgg.groupes_de_jeux "
            "(la règle a changé ?). Renommez l'ancien fichier et relancez le notebook 01."
        )
    if (split.groupby("groupe")["split"].nunique() > 1).any():
        raise ValueError(f"Dans {path}, un groupe de jeux est réparti dans plusieurs blocs.")


def make_split(df, path, groupes=None):
    """Découpe les jeux en entraînement / validation / test PAR GROUPES et sauvegarde
    le résultat dans un CSV (id, groupe, split).

    1. On met d'abord 20 % des groupes de côté : le TEST. On n'y touchera qu'une
       seule fois, à la toute fin du projet (notebook 05).
    2. Le reste est coupé en ENTRAÎNEMENT (80 %) et VALIDATION (20 %), toujours
       par groupes.
    Tous les jeux d'un groupe (rééditions, variantes) tombent dans le même bloc :
    le modèle ne peut pas « reconnaître » en validation un jeu vu à l'entraînement.

    Si le fichier existe déjà, on le relit et on VÉRIFIE qu'il correspond à la
    population et aux groupes actuels : tous les notebooks utilisent exactement
    les mêmes blocs.
    """
    path = Path(path)
    if groupes is None:
        groupes = groupes_de_jeux(df)
    groupes = pd.Series(np.asarray(groupes, dtype=object), index=df.index, name="groupe")

    if path.exists():
        split = pd.read_csv(path, dtype={"groupe": str})
        verifier_split(split, df, groupes, path)
        return split

    ids = df["id"].to_numpy()
    tirage = GroupShuffleSplit(n_splits=1, test_size=PART_TEST, random_state=SEED)
    i_reste, i_test = next(tirage.split(ids, groups=groupes))
    tirage = GroupShuffleSplit(n_splits=1, test_size=PART_VALIDATION, random_state=SEED)
    j_train, j_val = next(tirage.split(i_reste, groups=groupes.iloc[i_reste]))

    bloc = np.empty(len(ids), dtype=object)
    bloc[i_test] = "test"
    bloc[i_reste[j_train]] = "train"
    bloc[i_reste[j_val]] = "validation"
    split = (pd.DataFrame({"id": ids, "groupe": groupes.to_numpy(), "split": bloc})
             .sort_values("id").reset_index(drop=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False)
    return split


def charger_population(dossier_processed):
    """La population étudiée (nettoyée), avec le groupe et le bloc de chaque jeu."""
    from . import donnees

    pop = select_population(clean(donnees.charger_bgg()))
    split = make_split(pop, Path(dossier_processed) / FICHIER_SPLIT)
    return pop.merge(split, on="id")


# --------------------------------------------------------------------------
# 3. Le pipeline : de la table brute à la prédiction, appris bloc par bloc
# --------------------------------------------------------------------------
def separer_virgules(texte):
    """Découpe une case « mécaniques » ou « domaines » (utilisé par CountVectorizer)."""
    return split_list(texte)


def identite(jetons):
    """La colonne `jetons` contient déjà des listes de mots prétraités (src/texte.py)."""
    return jetons


class TfidfTextesNonVides(TfidfVectorizer):
    """TfidfVectorizer dont le vocabulaire et les IDF sont appris sur les seuls jeux
    qui ONT un texte (environ un jeu sur cinq).

    Sans cette précaution, les 80 % de jeux sans article compteraient comme des
    documents vides : `max_df=0.5` (« présent dans plus de la moitié des textes »)
    ne retirerait plus aucun mot, et les poids IDF changeraient. Un jeu sans texte
    reçoit une ligne de zéros ; la colonne `a_un_article` dit au modèle qu'il n'a pas
    d'article.
    """

    def fit(self, raw_documents, y=None):
        super().fit([doc for doc in raw_documents if len(doc) > 0])
        return self

    def fit_transform(self, raw_documents, y=None):
        return self.fit(raw_documents).transform(raw_documents)


def en_tableau_plein(matrice):
    """Matrice creuse -> tableau plein. La PCA centre les colonnes (elle retire leur
    moyenne), ce qui remplit les zéros ; selon la version de scikit-learn, elle refuse
    d'ailleurs une matrice creuse."""
    return matrice.toarray() if hasattr(matrice, "toarray") else np.asarray(matrice)


def branche_texte(min_df=5, max_df=0.5, n_composantes=None):
    """La branche « texte » du pipeline : TF-IDF, suivi d'une PCA (cours DS, ch. 10)
    si n_composantes est donné."""
    tfidf = TfidfTextesNonVides(analyzer=identite, min_df=min_df, max_df=max_df)
    if n_composantes is None:
        return tfidf
    return Pipeline([("tfidf", tfidf),
                     ("dense", FunctionTransformer(en_tableau_plein, accept_sparse=True, feature_names_out="one-to-one")),
                     ("pca", PCA(n_components=n_composantes, random_state=SEED))])


def creer_preparation(colonnes_numeriques=None, indicateurs_manquants=False, texte=None):
    """Transforme la table brute en variables, DANS le pipeline (cours DS, ch. 7.4).

    - num  : colonnes numériques ; médiane de l'entraînement pour les manquants (avec,
             si demandé, une colonne 0/1 « était manquant » par colonne), puis mise à l'échelle ;
    - meca : une colonne 0/1 par mécanique présente dans au moins 20 jeux
             d'entraînement (CountVectorizer binaire, min_df=20) ;
    - dom  : une colonne 0/1 par domaine ;
    - texte (facultatif) : la colonne `jetons`, transformée par `texte` (voir branche_texte).
    Tout est réappris à chaque tour de la validation croisée, sur les seuls jeux du tour.
    """
    if colonnes_numeriques is None:
        colonnes_numeriques = COLONNES_M0
    branches = [
        ("num", Pipeline([
            ("imputation", SimpleImputer(strategy="median", add_indicator=indicateurs_manquants,
                                         keep_empty_features=True)),
            ("echelle", StandardScaler()),
        ]), list(colonnes_numeriques)),
        ("meca", Pipeline([
            ("colonnes", CountVectorizer(tokenizer=separer_virgules, token_pattern=None,
                                         lowercase=False, binary=True, min_df=MIN_MECHANIC_COUNT)),
            ("echelle", StandardScaler(with_mean=False)),
        ]), "mechanics"),
        ("dom", Pipeline([
            ("colonnes", CountVectorizer(tokenizer=separer_virgules, token_pattern=None,
                                         lowercase=False, binary=True)),
            ("echelle", StandardScaler(with_mean=False)),
        ]), "domains"),
    ]
    if texte is not None:
        branches.append(("texte", texte, "jetons"))
    # Matrice dense, sauf avec le TF-IDF complet (des milliers de colonnes, presque toutes
    # à zéro) : elle est alors creuse. Avec la PCA (quelques dizaines de colonnes), elle
    # reste dense : la régression linéaire est exacte et XGBoost lit les zéros comme des
    # zéros (dans une matrice creuse, il les traite comme des valeurs manquantes).
    creuse = isinstance(texte, TfidfVectorizer)
    return ColumnTransformer(branches, sparse_threshold=0.3 if creuse else 0.0)


def estimateur(nom=MODELE):
    """Le modèle qui apprend à prédire la note, à partir des variables préparées."""
    if nom == "regression_lineaire":
        return LinearRegression()
    if nom == "ridge":
        return Ridge(alpha=1.0)   # alpha est réglé en validation croisée (notebook 03a)
    if nom == "random_forest":
        return RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    if nom == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=SEED)
    raise ValueError(f"Modèle inconnu : {nom}")


def creer_pipeline(nom=MODELE, colonnes_numeriques=None, indicateurs_manquants=False, texte=None):
    """Le modèle complet, de la table brute à la note : préparation puis estimateur.

    On lui donne directement les lignes du tableau Kaggle (avec, pour le texte, une
    colonne `jetons`) : jamais des colonnes déjà préparées (cours DS, ch. 8.3).
    """
    return Pipeline([
        ("preparation", creer_preparation(colonnes_numeriques, indicateurs_manquants, texte)),
        ("modele", estimateur(nom)),
    ])


def noms_des_variables(modele):
    """Noms lisibles des variables d'un pipeline entraîné : 'mech_Dice Rolling', 'year_published'..."""
    noms = modele[:-1].get_feature_names_out()
    remplacements = [("num__", ""), ("meca__", "mech_"), ("dom__", "domain_"), ("texte__", "texte_")]
    propres = []
    for nom in noms:
        for avant, apres in remplacements:
            if nom.startswith(avant):
                nom = apres + nom[len(avant):]
                break
        propres.append(str(nom))
    return propres


# --------------------------------------------------------------------------
# 4. Mesurer
# --------------------------------------------------------------------------
def metriques(y_vrai, y_predit):
    """Les trois métriques de régression du cours (chapitre 5)."""
    return {
        "mae": float(mean_absolute_error(y_vrai, y_predit)),
        "rmse": float(root_mean_squared_error(y_vrai, y_predit)),
        "r2": float(r2_score(y_vrai, y_predit)),
    }


def reference_naive(y_train, y_val):
    """La baseline du cours de Data Science : toujours répondre la médiane
    des notes d'entraînement. Le score à battre par n'importe quel modèle."""
    naive = DummyRegressor(strategy="median").fit(np.zeros((len(y_train), 1)), y_train)
    return metriques(y_val, naive.predict(np.zeros((len(y_val), 1))))


class BlocsParGroupes(GroupKFold):
    """GroupKFold à 5 blocs qui forme les mêmes blocs quelle que soit la version.

    GroupKFold range les groupes du plus grand au plus petit, puis met chaque
    groupe dans le bloc le moins rempli. Presque tous nos groupes ont la même
    taille (un seul jeu) : l'ordre entre groupes de même taille décide donc de
    la composition des blocs. Jusqu'à scikit-learn 1.8, ce tri n'est pas stable
    (np.argsort par défaut) et cet ordre peut changer avec la version de
    scikit-learn ou de numpy. Depuis la 1.9, le tri est stable. Cette classe
    reprend le calcul de la 1.9, pour obtenir les mêmes blocs partout.
    """

    def __init__(self, n_splits=N_BLOCS):
        super().__init__(n_splits=n_splits)

    def _iter_test_indices(self, X, y, groups):
        if groups is None:
            raise ValueError("Il faut donner les groupes.")
        groupes_uniques, idx = np.unique(np.asarray(groups), return_inverse=True)
        taille = np.bincount(idx)
        ordre = np.argsort(taille, kind="stable")[::-1]
        remplissage = np.zeros(self.n_splits)
        bloc_du_groupe = np.zeros(len(groupes_uniques))
        for g in ordre:
            bloc = np.argmin(remplissage)
            remplissage[bloc] += taille[g]
            bloc_du_groupe[g] = bloc
        blocs = bloc_du_groupe[idx]
        for b in range(self.n_splits):
            yield np.where(blocs == b)[0]


def blocs_de_validation_croisee(groupes=None):
    """GroupKFold à 5 blocs (un groupe entier dans un seul bloc) quand on connaît les groupes."""
    if groupes is None:
        return KFold(n_splits=N_BLOCS, shuffle=True, random_state=SEED)
    return BlocsParGroupes()


def _decrire(modele):
    """Une description courte d'un modèle, pour les fichiers de résultats."""
    if isinstance(modele, str):
        return modele
    final = modele.steps[-1][1] if isinstance(modele, Pipeline) else modele
    reglages = {k: v for k, v in final.get_params().items()
                if k in ("alpha", "n_estimators", "max_depth", "learning_rate")}
    texte = ", ".join(f"{k}={v}" for k, v in reglages.items())
    return f"{type(final).__name__}({texte})"


def entrainer_et_valider(X_train, y_train, X_val=None, y_val=None, nom="", modele=MODELE, groupes=None):
    """Mesure un modèle par validation croisée à 5 blocs sur l'entraînement, puis
    l'entraîne sur tout l'entraînement (et le mesure sur la validation si on la donne).
    Le test n'est PAS utilisé ici.

    - `modele` : un nom ("regression_lineaire", "random_forest", "xgboost") pour
      l'ancienne interface (X déjà préparé), ou un pipeline (bgg.creer_pipeline) qui
      part de la table brute ;
    - `groupes` : le groupe de chaque jeu d'entraînement. Avec les groupes, la
      validation croisée garde chaque groupe dans un seul bloc (GroupKFold) ; sans
      eux, elle tire les jeux au hasard (KFold), comme avant ;
    - `X_val=None` : pendant les réglages, on ne regarde PAS la validation (cours DS,
      ch. 8.4 : « Le score qui a servi à choisir n'est plus une estimation honnête »).

    Renvoie un dictionnaire de résultats et le modèle entraîné.
    """
    def nouveau():
        return creer_modele(modele) if isinstance(modele, str) else clone(modele)

    if groupes is None:
        warnings.warn("Validation croisée sans groupes (KFold) : passez groupes=... pour que les "
                      "rééditions d'un même jeu restent dans le même bloc.", stacklevel=2)
    else:
        groupes = np.asarray(groupes)
    cv = cross_validate(nouveau(), X_train, y_train, groups=groupes,
                        cv=blocs_de_validation_croisee(groupes), scoring=SCORING)
    mae_par_bloc = [float(-score) for score in cv["test_score"]]

    estimateur_final = nouveau().fit(X_train, y_train)
    if isinstance(estimateur_final, Pipeline) and "preparation" in estimateur_final.named_steps:
        n_variables = len(estimateur_final.named_steps["preparation"].get_feature_names_out())
    else:
        n_variables = X_train.shape[1]

    resultats = {
        "modele": nom,
        "algorithme": _decrire(modele),
        "n_variables": int(n_variables),
        "reglage_retenu": _decrire(estimateur_final),
        "validation_croisee": "GroupKFold" if groupes is not None else "KFold",
        "cv_mae_moyenne": float(np.mean(mae_par_bloc)),
        "cv_mae_ecart_type": float(np.std(mae_par_bloc, ddof=DDOF_ECART_TYPE)),
        "cv_mae_par_bloc": mae_par_bloc,
        "train_mae": metriques(y_train, estimateur_final.predict(X_train))["mae"],
    }
    if X_val is not None:
        resultats.update({f"validation_{k}": v
                          for k, v in metriques(y_val, estimateur_final.predict(X_val)).items()})
    return resultats, estimateur_final


def gain_demontre(reference, nouveau, sur="cv"):
    """Règle du cours (DS 4.8) : un écart plus petit que la dispersion de la validation
    croisée n'est pas une amélioration.

    Renvoie (gain, seuil, verdict). gain > 0 : le nouveau modèle se trompe moins.
    `sur="cv"` compare les MAE de validation croisée ; `sur="validation"` les MAE de validation.
    """
    cle = "cv_mae_moyenne" if sur == "cv" else "validation_mae"
    gain = reference[cle] - nouveau[cle]
    seuil = reference["cv_mae_ecart_type"]
    return float(gain), float(seuil), bool(gain > seuil)


def ecart_par_bloc(reference, nouveau):
    """Comparaison APPARIÉE de deux modèles mesurés sur les mêmes blocs (même GroupKFold) :
    la différence de MAE bloc par bloc, sa moyenne et son écart-type.

    Les deux modèles voient exactement les mêmes jeux à chaque tour : la bonne mesure du
    bruit est la dispersion de leurs DIFFÉRENCES, en général plus petite que la dispersion
    des scores eux-mêmes.
    """
    ecarts = np.array(reference["cv_mae_par_bloc"]) - np.array(nouveau["cv_mae_par_bloc"])
    return {"gain_moyen": float(ecarts.mean()),
            "ecart_type": float(ecarts.std(ddof=1)),
            "gains_par_bloc": [float(e) for e in ecarts]}


def predictions_hors_bloc(modele, X, y, groupes):
    """Prédictions « hors bloc » : chaque jeu d'entraînement est prédit par un modèle
    entraîné sans son groupe (cross_val_predict, mêmes blocs GroupKFold)."""
    return cross_val_predict(clone(modele), X, y, groups=np.asarray(groupes),
                             cv=BlocsParGroupes())


def comparer_par_jeu(y, pred_reference, pred_nouveau, masque=None, groupes=None):
    """Gain jeu par jeu : erreur absolue de la référence moins erreur du nouveau modèle.

    Renvoie le gain moyen et son intervalle de confiance à 95 % (gain > 0 : le nouveau
    modèle se trompe moins). Si `groupes` est donné, l'intervalle tient compte du fait
    que les jeux d'un même groupe ne sont pas indépendants (on additionne les gains
    groupe par groupe avant de mesurer leur dispersion).
    """
    y = np.asarray(y, dtype=float)
    gains = np.abs(y - np.asarray(pred_reference)) - np.abs(y - np.asarray(pred_nouveau))
    masque = np.ones(len(y), dtype=bool) if masque is None else np.asarray(masque, dtype=bool)
    gains = gains[masque]
    n = len(gains)
    moyenne = gains.mean()
    if groupes is None:
        erreur_type = gains.std(ddof=1) / np.sqrt(n)
    else:
        g = pd.Series(gains).groupby(np.asarray(groupes)[masque])
        sommes, tailles = g.sum().to_numpy(), g.size().to_numpy()
        n_groupes = len(sommes)
        erreur_type = np.sqrt(n_groupes / (n_groupes - 1)
                              * np.sum((sommes - moyenne * tailles) ** 2)) / n
    return {
        "n_jeux": int(n),
        "mae_reference": float(np.abs(y - np.asarray(pred_reference))[masque].mean()),
        "mae_nouveau": float(np.abs(y - np.asarray(pred_nouveau))[masque].mean()),
        "gain_moyen": float(moyenne),
        "ic95_bas": float(moyenne - 1.96 * erreur_type),
        "ic95_haut": float(moyenne + 1.96 * erreur_type),
    }


def evaluer_sur_test(modele, X_test, y_test, nom):
    """À n'appeler QU'UNE FOIS, à la fin du projet, pour les modèles retenus."""
    return {"modele": nom, **{f"test_{k}": v for k, v in metriques(y_test, modele.predict(X_test)).items()}}


def lire_configuration_m0(dossier_results):
    """La configuration de M0 choisie au notebook 01 (colonnes numériques, indicateurs de
    manque), relue dans results/m0_modele_de_base.json. Valeurs par défaut sinon."""
    import json

    chemin = Path(dossier_results) / "m0_modele_de_base.json"
    configuration = {"colonnes_numeriques": list(COLONNES_M0), "indicateurs_manquants": False}
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            configuration.update(json.load(f).get("configuration", {}))
    return configuration


# --------------------------------------------------------------------------
# 5. Ancienne interface (gardée pour le notebook 02b)
# --------------------------------------------------------------------------
# Plus aucun modèle ne passe par ici : tous utilisent le pipeline de la section 3.
# Seul le notebook 02b (étape 5) appelle encore preparer_m0, pour relire les jeux
# d'entraînement. Ces fonctions profitent des corrections (nettoyage, découpage par
# groupes, écart-type corrigé), mais la liste des mécaniques y est apprise une fois sur
# tout l'entraînement, hors du pipeline : elles ne servent donc plus à mesurer un modèle.
def creer_modele(nom=MODELE):
    """Ancienne interface : un modèle pour des variables DÉJÀ préparées (BaselineFeatures).

    - "regression_lineaire" : médiane pour les manquants, mise à l'échelle, régression ;
    - "random_forest" et "xgboost" : avec les réglages du chapitre 6 du cours.
    """
    if nom == "regression_lineaire":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             VarianceThreshold(1e-10),  # retire les colonnes constantes
                             StandardScaler(), LinearRegression())
    if nom == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1))
    if nom == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=SEED)
    raise ValueError(f"Modèle inconnu : {nom}")


class BaselineFeatures:
    """Ancienne interface : transforme le tableau Kaggle en variables numériques.

    - les colonnes numériques telles quelles ;
    - une colonne 0/1 par mécanique fréquente et par domaine ;
    - le nombre de mécaniques (manquant si les mécaniques sont inconnues) ;
    - deux colonnes 0/1 : mécaniques inconnues, domaines inconnus.

    Le vocabulaire des mécaniques est appris sur l'ENTRAÎNEMENT seulement (fit),
    puis appliqué tel quel à la validation et au test (transform). La nouvelle
    interface (creer_pipeline) le réapprend en plus à chaque tour de validation croisée.
    """

    def fit(self, train_df):
        counts = pd.Series([m for text in train_df["mechanics"] for m in split_list(text)]).value_counts()
        self.mechanics_ = sorted(counts[counts >= MIN_MECHANIC_COUNT].index)
        self.domains_ = sorted({d for text in train_df["domains"] for d in split_list(text)})
        return self

    def transform(self, df):
        X = df[NUMERIC_FEATURES].copy()
        mech_sets = df["mechanics"].apply(lambda t: set(split_list(t)))
        dom_sets = df["domains"].apply(lambda t: set(split_list(t)))
        mech = pd.DataFrame({f"mech_{m}": mech_sets.apply(lambda s, m=m: int(m in s)) for m in self.mechanics_})
        dom = pd.DataFrame({f"domain_{d}": dom_sets.apply(lambda s, d=d: int(d in s)) for d in self.domains_})
        X = pd.concat([X, mech, dom], axis=1)
        X["n_mechanics"] = df["n_mechanics"].values
        X["mecaniques_inconnues"] = df["mecaniques_inconnues"].values
        X["domaines_inconnus"] = df["domaines_inconnus"].values
        X.index = df["id"].values
        return X


def preparer_m0(dossier_processed):
    """Ancienne interface : population, blocs, variables et cible du modèle de base.

    Renvoie trois dictionnaires indexés par bloc ("train", "validation", "test") :
    - blocs : les lignes du tableau Kaggle, avec les colonnes `groupe` et `split` ;
    - X     : les variables de M0 (index = id du jeu) ;
    - y     : la cible.
    Le bloc test est préparé mais NE DOIT ÊTRE UTILISÉ que dans le notebook 05.
    """
    pop = charger_population(dossier_processed)
    blocs = {nom: pop[pop["split"] == nom].reset_index(drop=True) for nom in ["train", "validation", "test"]}
    features = BaselineFeatures().fit(blocs["train"])
    X = {nom: features.transform(b) for nom, b in blocs.items()}
    y = {nom: b[TARGET].values for nom, b in blocs.items()}
    return blocs, X, y


def ajouter_variables(X, nouvelles, indicateur=None):
    """Colle de nouvelles variables (un DataFrame avec une colonne `id`)
    aux variables de M0, jeu par jeu. Un jeu absent reçoit des NaN.

    Si `indicateur` est un nom de colonne (par exemple "a_un_article"), on ajoute
    une seule colonne 0/1 : 1 si le jeu a au moins une nouvelle variable renseignée,
    0 sinon. Sans elle, la régression linéaire remplace les valeurs manquantes par
    la médiane et ne sait pas qu'un jeu n'a pas de texte. C'est une règle fixe,
    calculée jeu par jeu, qui n'apprend rien des données : aucune fuite."""
    nouvelles = nouvelles.set_index("id")
    resultat = X.join(nouvelles, how="left")
    if indicateur is not None:
        renseigne = nouvelles.notna().any(axis=1)
        resultat[indicateur] = renseigne.reindex(X.index, fill_value=False).astype(int).values
    return resultat
