"""
Fonctions partagées par tous les notebooks du projet.

Pourquoi un fichier commun ?
La consigne demande de comparer le modèle de base et le modèle enrichi
« toutes choses égales par ailleurs » : même nettoyage, même découpage,
même algorithme, même réglage des hyperparamètres, même métrique.
En mettant tout cela ici, chaque notebook appelle EXACTEMENT le même code :
seules les variables (X) changent d'un modèle à l'autre.

Le protocole suit le cours de Data Science (MLSMM2151, chapitres 4 et 5) :
- trois blocs : entraînement (apprendre), validation (comparer et choisir),
  test (fermé à clé, ouvert UNE fois à la fin) ;
- une référence naïve (la médiane) avant tout modèle ;
- la validation croisée, annoncée avec sa moyenne ET son écart-type ;
- un écart plus petit que cette dispersion n'est pas une amélioration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split

# --------------------------------------------------------------------------
# Constantes du protocole (à ne JAMAIS changer entre modèle de base et enrichi)
# --------------------------------------------------------------------------
SEED = 42                 # graine aléatoire : tout le monde obtient les mêmes chiffres
PART_TEST = 0.20          # 20 % de tous les jeux : le test, fermé à clé
PART_VALIDATION = 0.20    # 20 % du reste : la validation (soit 16 % du total)
N_BLOCS = 5               # validation croisée à 5 blocs sur l'entraînement
MIN_RATINGS = 500         # population : jeux notés par au moins 500 utilisateurs
MIN_MECHANIC_COUNT = 20   # une mécanique doit apparaître dans >= 20 jeux d'entraînement

TARGET = "rating_average"

# Métrique principale : la MAE (erreur absolue moyenne), choisie AVANT le modèle.
# Elle se lit dans l'unité de la cible (« on se trompe de 0,3 point de note »).
# La RMSE et le R² sont donnés à côté, jamais à sa place.
SCORING = "neg_mean_absolute_error"

# Grille d'hyperparamètres, identique pour tous les modèles
PARAM_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_leaf_nodes": [15, 31],
    "min_samples_leaf": [20, 50],
}

# Colonnes retirées car elles « trichent » (fuite de données)
LEAKY_COLUMNS = [
    "bgg_rank",      # calculé à partir des notes : c'est presque la cible
    "users_rated",   # popularité sur le site, connue seulement après la sortie
    "owned_users",   # idem
]

NUMERIC_FEATURES = [
    "year_published",
    "min_players",
    "max_players",
    "play_time",
    "min_age",
    "complexity_average",
]


# --------------------------------------------------------------------------
# 1. Nettoyage
# --------------------------------------------------------------------------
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

    # Manquants déguisés : dans ce fichier, 0 veut dire « inconnu »
    # (un jeu ne dure pas 0 minute et ne se joue pas à 0 joueur)
    for col in ["min_players", "max_players", "play_time", "min_age", "complexity_average"]:
        df[col] = df[col].replace(0, np.nan)

    # Mécaniques et domaines : texte vide plutôt que NaN
    df["mechanics"] = df["mechanics"].fillna("")
    df["domains"] = df["domains"].fillna("")

    return df.reset_index(drop=True)


def select_population(df, min_ratings=MIN_RATINGS):
    """Garde les jeux notés par au moins `min_ratings` utilisateurs.

    Une moyenne calculée sur 30 votes est très bruitée, une moyenne sur 500
    votes est fiable. `users_rated` sert ici à CHOISIR les jeux, pas comme
    variable du modèle.
    """
    return df[df["users_rated"] >= min_ratings].reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Découpage en trois blocs (une seule fois, sauvegardé sur disque)
# --------------------------------------------------------------------------
def make_split(df, path):
    """Découpe les jeux en entraînement / validation / test et sauvegarde
    le résultat dans un CSV (id, split).

    1. On met d'abord 20 % des jeux de côté : le TEST. On n'y touchera
       qu'une seule fois, à la toute fin du projet (notebook 05).
    2. Le reste est coupé en ENTRAÎNEMENT (80 %) et VALIDATION (20 %).

    Si le fichier existe déjà, on le relit : tous les notebooks utilisent
    exactement les mêmes blocs. Avec la même graine, il serait de toute façon
    recréé à l'identique.
    """
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)

    reste, test = train_test_split(df["id"], test_size=PART_TEST, random_state=SEED)
    train, validation = train_test_split(reste, test_size=PART_VALIDATION, random_state=SEED)
    split = pd.concat([
        pd.DataFrame({"id": train, "split": "train"}),
        pd.DataFrame({"id": validation, "split": "validation"}),
        pd.DataFrame({"id": test, "split": "test"}),
    ]).sort_values("id")
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False)
    return split


# --------------------------------------------------------------------------
# 3. Variables du modèle de base
# --------------------------------------------------------------------------
def split_list(text):
    """'Dice Rolling, Hand Management' -> ['Dice Rolling', 'Hand Management']"""
    return [item.strip() for item in text.split(",") if item.strip()]


class BaselineFeatures:
    """Transforme le tableau Kaggle en variables numériques.

    - les colonnes numériques telles quelles ;
    - une colonne 0/1 par mécanique fréquente ;
    - une colonne 0/1 par domaine ;
    - le nombre de mécaniques.

    Le vocabulaire des mécaniques est appris sur l'ENTRAÎNEMENT seulement
    (méthode fit), puis appliqué tel quel à la validation et au test
    (méthode transform) : ces blocs ne doivent rien influencer.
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
        X["n_mechanics"] = mech_sets.apply(len)
        X.index = df["id"].values
        return X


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


def entrainer_et_valider(X_train, y_train, X_val, y_val, nom):
    """Règle le modèle par validation croisée sur l'entraînement, puis le
    mesure sur la validation. Le test n'est PAS utilisé ici.

    Renvoie un dictionnaire de résultats et le modèle entraîné.
    """
    blocs = KFold(n_splits=N_BLOCS, shuffle=True, random_state=SEED)
    recherche = GridSearchCV(
        HistGradientBoostingRegressor(random_state=SEED),
        PARAM_GRID,
        cv=blocs,
        scoring=SCORING,
        n_jobs=-1,
    )
    recherche.fit(X_train, y_train)

    meilleur = recherche.best_index_
    mae_par_bloc = [-recherche.cv_results_[f"split{k}_test_score"][meilleur] for k in range(N_BLOCS)]
    modele = recherche.best_estimator_

    resultats = {
        "modele": nom,
        "n_variables": X_train.shape[1],
        "reglage_retenu": recherche.best_params_,
        "cv_mae_moyenne": float(np.mean(mae_par_bloc)),
        "cv_mae_ecart_type": float(np.std(mae_par_bloc)),
        "cv_mae_par_bloc": mae_par_bloc,
        "train_mae": metriques(y_train, modele.predict(X_train))["mae"],
        **{f"validation_{k}": v for k, v in metriques(y_val, modele.predict(X_val)).items()},
    }
    return resultats, modele


def evaluer_sur_test(modele, X_test, y_test, nom):
    """À n'appeler QU'UNE FOIS, à la fin du projet, pour les modèles retenus."""
    return {"modele": nom, **{f"test_{k}": v for k, v in metriques(y_test, modele.predict(X_test)).items()}}


# --------------------------------------------------------------------------
# 5. Raccourcis pour les notebooks 03, 04 et 05
# --------------------------------------------------------------------------
def preparer_m0(dossier_processed):
    """Refait en une ligne ce que fait le notebook 01 : population, blocs,
    variables et cible du modèle de base.

    Renvoie trois dictionnaires indexés par bloc ("train", "validation", "test") :
    - blocs : les lignes du tableau Kaggle ;
    - X     : les variables de M0 (index = id du jeu) ;
    - y     : la cible.
    Le bloc test est préparé mais NE DOIT ÊTRE UTILISÉ que dans le notebook 05.
    """
    from . import donnees

    pop = select_population(clean(donnees.charger_bgg()))
    split = make_split(pop, Path(dossier_processed) / "split.csv")
    pop = pop.merge(split, on="id")
    blocs = {nom: pop[pop["split"] == nom].reset_index(drop=True) for nom in ["train", "validation", "test"]}
    features = BaselineFeatures().fit(blocs["train"])
    X = {nom: features.transform(b) for nom, b in blocs.items()}
    y = {nom: b[TARGET].values for nom, b in blocs.items()}
    return blocs, X, y


def ajouter_variables(X, nouvelles):
    """Colle de nouvelles variables (un DataFrame avec une colonne `id`)
    aux variables de M0, jeu par jeu. Un jeu absent reçoit des NaN."""
    return X.join(nouvelles.set_index("id"), how="left")
