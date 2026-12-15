# Projet Web Mining (MLSMM2153) : prédire la note d'un jeu de société

**Question** : peut-on mieux prédire la note moyenne d'un jeu de société sur BoardGameGeek en ajoutant de l'information trouvée en ligne (Wikipedia, Wikidata) ?

- **Données** : [Board Games (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/board-games), données BoardGameGeek collectées en février 2021.
- **Cible** : `Rating Average` (régression). **Métrique principale** : MAE (RMSE et R² en complément).
- **Population** : jeux notés par au moins 500 utilisateurs (4 298 jeux).

## Le scénario de prédiction

Une question de prédiction n'a de sens que si l'on sait **à quel moment** on prédit, et donc ce que l'on connaît à ce moment-là. Notre scénario : **prédire la note d'un jeu déjà connu sur BoardGameGeek en février 2021**, à partir de ses caractéristiques (année, joueurs, durée, âge, complexité, mécaniques, domaines) et de ce que le web disait de lui **à la même date**.

- On n'utilise pas le rang BGG : il est calculé à partir des notes (une fuite, quel que soit le scénario).
- On écarte aussi le nombre de votants et le nombre de possesseurs : ils mesurent la popularité du jeu sur le site, pas le jeu lui-même (le notebook 01 mesure ce qu'ils apporteraient). Le nombre de votants sert seulement à choisir les jeux étudiés.
- La complexité (`Complexity Average`) est elle aussi une moyenne de votes des membres de BGG. On la garde, car elle décrit le jeu et non son succès, mais c'est un choix assumé : le notebook 01 mesure ce que coûte son retrait (analyse de sensibilité).
- Les articles Wikipedia sont lus **tels qu'ils étaient le 28 février 2021** (API MediaWiki, révision datée) : un article ne peut pas parler d'un succès postérieur aux notes. Pour la même raison que le nombre de votants, les phrases des descriptions qui parlent du succès du jeu (prix, ventes, classement BGG) sont retirées avant le Text Mining (notebook 02b).
- Conséquence : les conclusions ne valent que pour des jeux déjà établis (au moins 500 votes), pas pour un jeu qui vient de sortir (biais de survie, notebook 01).

## Structure du dépôt

```
├── data/
│   └── README.md                     # d'où viennent les données (aucun fichier de données ici)
├── notebooks/
│   ├── 01_exploration_baseline.ipynb # nettoyage, découpage par groupes, modèle de base M0
│   ├── 02_collecte_web.ipynb         # Wikidata (SPARQL) et Wikipedia (API MediaWiki, février 2021)
│   ├── 02b_controle_corpus.ipynb     # qualité du corpus : fuites, doublons, couverture
│   ├── 02c_controle_createurs.ipynb  # auteurs et éditeurs nettoyés, liens entre jeux
│   ├── 03a_tfidf.ipynb               # A : prétraitement commun + TF-IDF (M1)
│   ├── 03b_doc2vec.ipynb             # B : Doc2Vec (M2)
│   ├── 03c_bert.ipynb                # C : à venir
│   ├── 04a_graphe.ipynb              # C : graphe jeux - créateurs
│   ├── 04b_mesures.ipynb             # B : à venir
│   ├── 04c_gephi.ipynb               # A : à venir
│   └── 05_comparaison.ipynb          # A : à venir
├── src/
│   ├── donnees.py  # où vivent les données (Drive sur Colab, data/ en local), téléchargement Kaggle
│   ├── bgg.py      # nettoyage, groupes et découpage, pipeline, mesures (partagés par tous les notebooks)
│   ├── texte.py    # prétraitement commun du texte, retrait des phrases de succès (TF-IDF et Doc2Vec)
│   └── wiki.py     # Wikidata (SPARQL) et Wikipedia (API MediaWiki datée), lecture des articles
├── results/        # scores de chaque modèle (petits JSON, versionnés avec le notebook qui les produit)
├── requirements.txt
└── .gitignore      # aucune donnée versionnée
```

## Reproduire les analyses

**Sur Google Colab (recommandé)** :
1. Ouvrir un notebook depuis GitHub dans Colab.
2. La première cellule clone le code depuis ce dépôt et monte votre Google Drive : les données vivent dans `MyDrive/web_mining_bgg/`.
3. Lancer les notebooks **dans l'ordre** : 01, 02, 02b, 02c, 03a, 03b, puis les suivants, chacun avec « Exécution > Redémarrer et tout exécuter ».
4. Enregistrer dans le dépôt chaque notebook **avec** les fichiers de `results/` qu'il produit (un même commit pour le code et ses résultats).

**Sur votre PC** : `pip install -r requirements.txt`, puis lancer les notebooks depuis le dossier `notebooks/` ; les données sont écrites dans `data/`.

**Versions** : le code tourne avec Python 3.11 à 3.13 et scikit-learn 1.4 à 1.10. Mais pour que tout le groupe obtienne exactement les mêmes chiffres, il faut les mêmes versions : par exemple, `GroupKFold` ne forme pas les mêmes blocs de validation croisée avec scikit-learn 1.4 et 1.10. Figer les versions de Colab dans `requirements.txt` (la commande est en tête du fichier).

Le notebook 02 s'identifie auprès de Wikimedia avec l'URL de ce dépôt (`HEADERS`, dans `src/wiki.py`) : il n'y a rien à configurer, et aucune adresse personnelle ne doit être écrite dans le dépôt.

**Après la mise à jour du protocole (découpage par groupes)** : l'ancien `processed/split.csv` (découpage jeu par jeu) n'est plus accepté. Le renommer (par exemple `split_ancien_aleatoire.csv`), puis relancer tous les notebooks dans l'ordre : le notebook 01 crée le nouveau découpage, et le message d'erreur l'explique si on l'oublie.

## Protocole de comparaison

Il suit le cours de Data Science (MLSMM2151, chapitres 4 à 8).

- **Trois blocs**, fixés une fois pour toutes (graine 42) : **entraînement** (environ 64 % des jeux), **validation** (environ 16 %), **test** (environ 20 %). Le découpage se fait **par groupes de jeux** : un jeu et ses rééditions (« Pandemic » et « Pandemic Legacy », « 7 Wonders » et « 7 Wonders Duel ») sont toujours dans le même bloc (`GroupShuffleSplit`), pour que le modèle ne puisse pas « reconnaître » en validation un jeu vu à l'entraînement. Le test est fermé à clé et ouvert une seule fois, dans le notebook 05.
- **Référence naïve** : toujours répondre la note médiane de l'entraînement.
- **Modèle de base M0** : une régression linéaire (lisible), et XGBoost comme seconde référence. Chaque modèle enrichi (M1, M2…) est comparé à M0 avec le même algorithme des deux côtés : seul le jeu de variables change.
- **Un seul pipeline** (`bgg.creer_pipeline`) : tout ce qui apprend quelque chose des données (médianes, liste des mécaniques, vocabulaire TF-IDF, SVD…) est réappris à chaque tour de la validation croisée.
- **Validation croisée à 5 blocs par groupes** (`GroupKFold`) sur l'entraînement, annoncée avec sa moyenne **et** son écart-type : un gain plus petit que cet écart-type n'est pas une amélioration. Les modèles étant mesurés sur les mêmes blocs, on donne aussi le gain bloc par bloc et jeu par jeu, avec un intervalle de confiance.
- Les réglages sont choisis en validation croisée ; le bloc de **validation** ne sert qu'**une fois** par modèle retenu.
- `BGG Rank` est exclu (fuite : calculé à partir des notes) ; `Users Rated` et `Owned Users` aussi (popularité sur le site, pas une caractéristique du jeu). Les trois sont listées dans `bgg.LEAKY_COLUMNS`.

## Avancement

Les chiffres de la première exécution sont donnés pour mémoire. Le protocole ayant changé (découpage par groupes, pipeline, corpus daté), tous les notebooks sont **à réexécuter** et les chiffres **à mettre à jour**.

| Étape | Notebook | Statut | Résultat (validation) |
|---|---|---|---|
| Référence naïve (médiane) | 01 | à réexécuter | [À COMPLÉTER] (première exécution : MAE 0,539) |
| 1. Modèle de base M0 (Kaggle, régression linéaire) | 01 | à réexécuter | [À COMPLÉTER] (première exécution : MAE 0,399, CV 0,408 ± 0,011, R² 0,46) |
| 2. Collecte Wikidata + Wikipedia (février 2021) | 02 | à réexécuter | couverture [À COMPLÉTER] (première exécution, articles du jour : 20,4 %) |
| 2b. Contrôle du corpus | 02b | à réexécuter, contrôles à la main à faire | [À COMPLÉTER] |
| 2c. Auteurs, éditeurs, liens | 02c | à réexécuter, contrôle à la main à faire | [À COMPLÉTER] |
| 3a. Prétraitement commun + TF-IDF (M1) | 03a | à réexécuter | [À COMPLÉTER] (première exécution : MAE 0,396, pas d'amélioration démontrée) |
| 3b. Doc2Vec (M2) | 03b | à réexécuter, puis à adapter au pipeline | [À COMPLÉTER] |
| 3c. BERT + fine-tuning (M3) | 03c | à faire | |
| 4. Link Analysis (graphe, mesures, Gephi) | 04a-c | 04a à réexécuter, 04b-c à faire | |
| 5. Comparaison, ablation, ouverture du test | 05 | à faire | |

## Résultats (validation, mêmes blocs pour tous les modèles)

| Modèle | Variables | CV (MAE, moyenne ± écart-type) | MAE validation | MAE validation, jeux avec texte |
|---|---|---|---|---|
| Référence naïve | aucune | | [À COMPLÉTER] | |
| M0 (régression linéaire) | Kaggle | [À COMPLÉTER] | [À COMPLÉTER] | [À COMPLÉTER] |
| M0 (XGBoost) | Kaggle | [À COMPLÉTER] | [À COMPLÉTER] | |
| M1 (TF-IDF + SVD) | Kaggle + texte | [À COMPLÉTER] | [À COMPLÉTER] | [À COMPLÉTER] |
| M1 (Ridge, TF-IDF complet) | Kaggle + texte | [À COMPLÉTER] | [À COMPLÉTER] | [À COMPLÉTER] |
