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

**Versions** : le code tourne avec Python 3.11 à 3.13 et scikit-learn 1.4 à 1.10. Jusqu'à scikit-learn 1.8, `GroupKFold` ne forme pas toujours les mêmes blocs de validation croisée (son tri des groupes n'est pas stable) : `bgg.BlocsParGroupes` reprend le calcul de la 1.9 et donne les mêmes blocs avec toutes les versions. Pour obtenir exactement les mêmes chiffres, il reste prudent d'avoir les mêmes versions. Figer les versions de Colab dans `requirements.txt` (la commande est en tête du fichier).

Le notebook 02 s'identifie auprès de Wikimedia avec l'URL de ce dépôt (`HEADERS`, dans `src/wiki.py`) : il n'y a rien à configurer, et aucune adresse personnelle ne doit être écrite dans le dépôt.

**Après la mise à jour du protocole (découpage par groupes)** : l'ancien `processed/split.csv` (découpage jeu par jeu) n'est plus accepté. Le renommer (par exemple `split_ancien_aleatoire.csv`), puis relancer tous les notebooks dans l'ordre : le notebook 01 crée le nouveau découpage, et le message d'erreur l'explique si on l'oublie.

## Protocole de comparaison

Il suit le cours de Data Science (MLSMM2151, chapitres 4 à 8).

- **Trois blocs**, fixés une fois pour toutes (graine 42) : **entraînement** (environ 64 % des jeux), **validation** (environ 16 %), **test** (environ 20 %). Le découpage se fait **par groupes de jeux** : un jeu et ses rééditions (« Pandemic » et « Pandemic Legacy », « 7 Wonders » et « 7 Wonders Duel ») sont toujours dans le même bloc (`GroupShuffleSplit`), pour que le modèle ne puisse pas « reconnaître » en validation un jeu vu à l'entraînement. Le test est fermé à clé et ouvert une seule fois, dans le notebook 05.
- **Référence naïve** : toujours répondre la note médiane de l'entraînement.
- **Modèle de base M0** : une régression linéaire, référence simple et lisible (pas le meilleur modèle possible). Chaque modèle enrichi (M1, M2…) est comparé à M0 : seul le jeu de variables change. Au 03a, la même comparaison est refaite avec XGBoost, comme contrôle de robustesse (le gain du texte tient-il face à un modèle plus fort ?).
- **Un seul pipeline** (`bgg.creer_pipeline`) : tout ce qui apprend quelque chose des données (médianes, liste des mécaniques, vocabulaire TF-IDF, SVD…) est réappris à chaque tour de la validation croisée.
- **Validation croisée à 5 blocs par groupes** (`GroupKFold`) sur l'entraînement, annoncée avec sa moyenne **et** son écart-type : un gain plus petit que cet écart-type n'est pas une amélioration. Les modèles étant mesurés sur les mêmes blocs, on donne aussi le gain bloc par bloc et jeu par jeu, avec un intervalle de confiance.
- Les réglages sont choisis en validation croisée ; le bloc de **validation** ne sert qu'**une fois** par modèle retenu.
- `BGG Rank` est exclu (fuite : calculé à partir des notes) ; `Users Rated` et `Owned Users` aussi (popularité sur le site, pas une caractéristique du jeu). Les trois sont listées dans `bgg.LEAKY_COLUMNS`.

## Avancement

Les chiffres de la première exécution sont donnés pour mémoire. Le protocole ayant changé (découpage par groupes, pipeline, corpus daté), les notebooks 01, 02, 02b et 03a ont été réexécutés et leurs analyses mises à jour ; les autres sont **à réexécuter**.

| Étape | Notebook | Statut | Résultat |
|---|---|---|---|
| Référence naïve (médiane) | 01 | fait | MAE de validation 0,550 (première exécution : 0,539) |
| 1. Modèle de base M0 (Kaggle, régression linéaire) | 01 | fait | MAE de validation 0,368, CV 0,375 ± 0,010, R² 0,53 (première exécution : MAE 0,399, CV 0,408 ± 0,011, R² 0,46) |
| 2. Collecte Wikidata + Wikipedia (février 2021) | 02 | fait | 44,0 % des jeux dans Wikidata, 20,4 % reliés à un article ; 781 articles existaient fin février 2021 (18,2 %), 764 après le retrait de 17 articles hors sujet (17,8 %) |
| 2b. Contrôle du corpus | 02b | fait | 1 207 phrases de succès retirées (57 % des descriptions) ; 88 jeux partagent 41 textes ; 1 réédition croisée (validation) ; jointure : 1 article manqué sur 100 jeux vérifiés à la main (intervalle de confiance à 95 % : de 0,03 % à 5,4 %) |
| 2c. Auteurs, éditeurs, liens | 02c | à réexécuter (accès à Wikipedia), contrôle à la main à faire | |
| 3a. Prétraitement commun + TF-IDF (M1) | 03a | fait | pas d'amélioration démontrée : MAE de validation 0,368 (SVD) et 0,363 (Ridge), contre 0,368 pour M0 et 0,367 pour M0 + `a_un_article` |
| 3b. Doc2Vec (M2) | 03b | à réexécuter, puis à adapter au pipeline | |
| 3c. BERT + fine-tuning (M3) | 03c | à faire | |
| 4. Link Analysis (graphe, mesures, Gephi) | 04a-c | 04a à réexécuter (et à adapter : il lit les liens des 17 articles hors sujet), 04b-c à faire | |
| 5. Comparaison, ablation, ouverture du test | 05 | à faire | |

## Résultats (validation, mêmes blocs pour tous les modèles)

La validation croisée du 03a regroupe aussi les jeux qui partagent un article ou un texte presque identique : M0 y fait 0,373 ± 0,014, contre 0,375 ± 0,010 au notebook 01. Toutes les lignes ci-dessous, sauf la référence naïve, viennent du 03a.

| Modèle | Variables | CV (MAE, moyenne ± écart-type) | MAE validation | R² validation | MAE validation, 118 jeux avec texte |
|---|---|---|---|---|---|
| Référence naïve | aucune | | 0,550 | | |
| M0 (régression linéaire) | Kaggle | 0,373 ± 0,014 | 0,368 | 0,534 | 0,355 |
| M0 + `a_un_article` | Kaggle + présence d'un article | 0,371 ± 0,014 | 0,367 | 0,537 | 0,355 |
| M1 (TF-IDF + SVD, 100 dimensions) | Kaggle + texte | 0,367 ± 0,017 | 0,368 | 0,544 | 0,366 |
| M1 (Ridge, TF-IDF complet, 3 481 racines) | Kaggle + texte | 0,365 ± 0,016 | 0,363 | 0,545 | 0,342 |
| XGBoost, colonnes de M0 (contrôle de robustesse) | Kaggle | 0,342 ± 0,016 | 0,340 | 0,602 | 0,332 |
| XGBoost, M0 + `a_un_article` | Kaggle + présence d'un article | 0,338 ± 0,015 | 0,335 | 0,609 | 0,301 |
| M1 (XGBoost, TF-IDF + SVD) | Kaggle + texte | 0,340 ± 0,014 | 0,340 | 0,597 | 0,326 |

**Lecture (03a)** : aucun modèle avec le texte ne fait mieux que sa référence au-delà de l'écart-type (0,014). Sur les 501 jeux d'entraînement avec texte, prédits hors bloc, le gain de M1 est de −0,002 (SVD, intervalle de −0,023 à +0,019) et de +0,009 (Ridge, de −0,008 à +0,025). Le contrôle négatif (textes mélangés entre les jeux) montre que les mots portent une information réelle sur le jeu décrit (+0,04 par rapport aux textes mélangés), mais elle recoupe en grande partie les colonnes Kaggle. XGBoost bat la régression linéaire sur les colonnes Kaggle (0,342 contre 0,373 en CV), et le texte ne l'aide pas non plus.
