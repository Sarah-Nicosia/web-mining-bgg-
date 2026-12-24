# Projet Web Mining (MLSMM2153) : prédire la note d'un jeu de société

**Question** : peut-on mieux prédire la note moyenne d'un jeu de société sur BoardGameGeek en ajoutant de l'information trouvée en ligne (Wikipedia, Wikidata) ?

**Réponse** : le web aide très peu. Sur les 862 jeux du test, l'erreur moyenne passe de 0,380 à 0,374 point de note quand on ajoute le texte et le graphe aux colonnes Kaggle. Ce gain est trop petit pour parler d'amélioration (voir [Résultats](#résultats)).

- **Données** : [Board Games (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/board-games), données BoardGameGeek collectées en février 2021.
- **Cible** : `Rating Average` (régression). **Métrique principale** : MAE (RMSE et R² en complément).
- **Population** : jeux notés par au moins 500 utilisateurs (4 298 jeux).

## Le scénario de prédiction

Une question de prédiction n'a de sens que si l'on sait **à quel moment** on prédit, et donc ce que l'on connaît à ce moment-là. Notre scénario : **prédire la note d'un jeu déjà connu sur BoardGameGeek en février 2021**, à partir de ses caractéristiques (année, joueurs, durée, âge, complexité, mécaniques, domaines) et de ce que le web disait de lui **à la même date**.

- On n'utilise pas le rang BGG : il est calculé à partir des notes (une fuite, quel que soit le scénario).
- On écarte aussi le nombre de votants et le nombre de possesseurs : ils mesurent la popularité du jeu sur le site, pas le jeu lui-même (le notebook 01 mesure ce qu'ils apporteraient). Le nombre de votants sert seulement à choisir les jeux étudiés.
- La complexité (`Complexity Average`) est elle aussi une moyenne de votes des membres de BGG. On la garde, car elle décrit le jeu et non son succès, mais c'est un choix assumé : le notebook 01 mesure ce que coûte son retrait (analyse de sensibilité).
- Les articles Wikipedia sont lus **tels qu'ils étaient le 28 février 2021** (API MediaWiki, révision datée) : un article ne peut pas parler d'un succès postérieur aux notes. Pour la même raison que le nombre de votants, les phrases des descriptions qui parlent du succès du jeu (prix, ventes, classement BGG) sont retirées avant le Text Mining (notebook 02b).
- **Une exception : Wikidata.** Il relie les jeux à leur article et donne une partie des auteurs et des éditeurs, mais on l'a interrogé en décembre 2026, pas en février 2021. 392 des 1 006 jeux du graphe (39 %) n'y sont que grâce à lui, et un jeu devenu connu après 2021 a plus de chances d'y figurer. C'est une limite : sur l'entraînement, le petit gain du graphe vient surtout de ces jeux (notebooks 04a, étape 5.5, et 04b, étape 5).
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
│   ├── 03c_bert.ipynb                # C : BERT tel quel (M3) et réentraîné (M3b)
│   ├── 04a_graphe.ipynb              # C : graphe jeux - créateurs
│   ├── 04b_mesures_graphe.ipynb      # B : mesures de Link Analysis (M4)
│   ├── 04c_gephi.ipynb               # A : image du graphe dans Gephi, communautés
│   └── 05_comparaison.ipynb          # A : comparaison des modèles, ablation, ouverture du test
├── src/
│   ├── donnees.py  # où vivent les données (Drive sur Colab, data/ en local), téléchargement Kaggle
│   ├── bgg.py      # nettoyage, groupes et découpage, pipeline, mesures (partagés par tous les notebooks)
│   ├── texte.py    # retrait des phrases de succès (tous les modèles), prétraitement (TF-IDF et Doc2Vec)
│   └── wiki.py     # Wikidata (SPARQL) et Wikipedia (API MediaWiki datée), lecture des articles
├── results/        # scores de chaque modèle (petits JSON, versionnés avec le notebook qui les produit)
│   ├── m0_modele_de_base.json        # 01
│   ├── m1_tfidf.json                 # 03a
│   ├── m2_doc2vec.json               # 03b
│   ├── m3_bert.json                  # 03c
│   ├── m4_graphe.json                # 04b
│   ├── m4_communautes.json           # 04c
│   └── comparaison_finale.json       # 05 : comparaison, ablation, scores du test
├── requirements.txt
└── .gitignore      # aucune donnée versionnée
```

A, B et C désignent les trois membres du groupe.

## Reproduire les analyses

**Sur Google Colab (recommandé)** :
1. Ouvrir un notebook depuis GitHub dans Colab.
2. La première cellule clone le code depuis ce dépôt et monte le Google Drive : les données vivent dans `MyDrive/web_mining_bgg/`.
3. Lancer les notebooks **dans l'ordre** : 01, 02, 02b, 02c, 03a, 03b, 03c, 04a, 04b, 04c, 05, chacun avec « Exécution > Redémarrer et tout exécuter ».
4. Enregistrer dans le dépôt chaque notebook **avec** les fichiers de `results/` qu'il produit (un même commit pour le code et ses résultats) : les notebooks suivants les relisent.

**À savoir avant de relancer** :
- **02 et 02c** : le 02 interroge Wikidata et le 02c interroge Wikipedia, dans leur version du jour. Les relancer peut changer leurs fichiers, et donc tous les résultats qui suivent. Nos fichiers datent de décembre 2026.
- **03b** : la recherche du meilleur réglage de Doc2Vec prend plus d'une heure. Son tableau est gardé dans `processed/doc2vec_grille.csv` et relu s'il existe. Il suffit de supprimer ce fichier pour refaire le calcul.
- **03c** : il vaut mieux choisir une session avec GPU, BERT y est beaucoup plus rapide.
- **04c** : l'image du graphe est faite à la main dans Gephi, à partir de `processed/graphe_gephi.gexf`, puis rangée dans `processed/graphe_gephi.png`. Les réglages sont à l'étape 4 du notebook.
- **05** se lance en dernier : il relit les variables et les scores des autres notebooks, et il ouvre le test.

**Sur un PC** : `pip install -r requirements.txt`, puis lancer les notebooks depuis le dossier `notebooks/` ; les données sont écrites dans `data/`.

**Versions** : le code tourne avec Python 3.12 ou 3.13 et scikit-learn 1.4 à 1.10. Jusqu'à scikit-learn 1.8, `GroupKFold` ne forme pas toujours les mêmes blocs de validation croisée (son tri des groupes n'est pas stable) : `bgg.BlocsParGroupes` reprend le calcul de la 1.9 et donne les mêmes blocs avec toutes les versions. Pour obtenir exactement les mêmes chiffres, il reste prudent d'avoir les mêmes versions. Les versions à installer sont dans `requirements.txt`.

Les notebooks 02 et 02c s'identifient auprès de Wikimedia avec l'URL de ce dépôt (`HEADERS`, dans `src/wiki.py`) : il n'y a rien à configurer, et aucune adresse personnelle ne doit être écrite dans le dépôt.

## Protocole de comparaison

Il suit le cours de Data Science (MLSMM2151, chapitres 4 à 8).

- **Trois blocs**, fixés une fois pour toutes (graine 42) : **entraînement** (environ 64 % des jeux), **validation** (environ 16 %), **test** (environ 20 %). Le découpage se fait **par groupes de jeux** : un jeu et ses rééditions (« Pandemic » et « Pandemic Legacy », « 7 Wonders » et « 7 Wonders Duel ») sont toujours dans le même bloc (`GroupShuffleSplit`), pour que le modèle ne puisse pas « reconnaître » en validation un jeu vu à l'entraînement. Le test reste fermé jusqu'à la fin : il n'est ouvert qu'une seule fois, à l'étape 6 du notebook 05, pour M0 et le modèle final.
- **Référence naïve** : toujours répondre la note médiane de l'entraînement.
- **Modèle de base M0** : une régression linéaire sur les colonnes Kaggle, simple et lisible. Ce n'est pas le meilleur modèle possible : avec les mêmes colonnes, Random Forest et XGBoost se trompent moins (0,351 et 0,346 en validation croisée, contre 0,375 ; notebook 01, étape 9). On garde la régression linéaire, car on veut mesurer ce que le web apporte, pas trouver le meilleur algorithme.
- **Modèles enrichis (M1 à M4)** : les colonnes de M0, plus des variables tirées du web. Ils sont linéaires eux aussi (régression linéaire ou Ridge), et chacun est comparé à une référence du même type : seules les variables changent. Pour le texte, la référence est M0 + `a_un_article`, une colonne 0/1 qui dit si le jeu a un article. On sépare ainsi l'effet des mots de l'effet d'avoir un article. `graphe_present` joue le même rôle pour le graphe.
- **Un seul pipeline** (`bgg.creer_pipeline`) : tout ce qui apprend quelque chose des données (médianes, liste des mécaniques, vocabulaire TF-IDF, axes de la PCA, vecteurs Doc2Vec…) est réappris à chaque tour de la validation croisée. Les vecteurs de BERT tel quel et les mesures du graphe sont calculés une seule fois, avant : ils n'utilisent aucune note. BERT réentraîné apprend avec les notes, on en entraîne donc un par tour (notebook 03c, étape 8).
- **Validation croisée à 5 blocs par groupes** (`GroupKFold`) sur l'entraînement, annoncée avec sa moyenne **et** son écart-type : un gain plus petit que cet écart-type n'est pas une amélioration. Les modèles étant mesurés sur les mêmes blocs, on donne aussi le gain bloc par bloc et jeu par jeu, avec un intervalle de confiance.
- Les réglages sont choisis en validation croisée ; le bloc de **validation** ne sert qu'**une fois** par modèle retenu.
- `BGG Rank` est exclu (fuite : calculé à partir des notes) ; `Users Rated` et `Owned Users` aussi (popularité sur le site, pas une caractéristique du jeu). Les trois sont listées dans `bgg.LEAKY_COLUMNS`.

## Ce que donne chaque notebook

| Étape | Notebook | Résultat |
|---|---|---|
| Référence naïve (médiane) | 01 | MAE de validation 0,550 |
| 1. Modèle de base M0 (Kaggle, régression linéaire) | 01 | MAE de validation 0,368, CV 0,375 ± 0,010, R² 0,53 |
| 2. Collecte Wikidata + Wikipedia (février 2021) | 02 | 44,0 % des jeux dans Wikidata, 20,4 % reliés à un article ; 781 articles existaient fin février 2021 (18,2 %), 764 après le retrait de 17 articles hors sujet (17,8 %) |
| 2b. Contrôle du corpus | 02b | 1 207 phrases de succès retirées (57 % des descriptions) ; 88 jeux partagent 41 textes ; 1 réédition croisée (validation) ; jointure : 1 article manqué sur 100 jeux vérifiés à la main (intervalle de confiance à 95 % : de 0,03 % à 5,45 %) |
| 2c. Auteurs, éditeurs, liens | 02c | 454 auteurs et 201 éditeurs pour 876 jeux (20 %), 733 liens entre jeux ; la règle qui choisit l'éditeur d'origine est juste pour 14 jeux sur 20 vérifiés |
| 3a. TF-IDF (M1) | 03a | pas d'amélioration démontrée : MAE de validation 0,368 (PCA) et 0,363 (Ridge), contre 0,367 pour M0 + `a_un_article` |
| 3b. Doc2Vec (M2) | 03b | pas d'amélioration démontrée : MAE de validation 0,367, comme M0 + `a_un_article` (24 réglages essayés) |
| 3c. BERT tel quel (M3) et réentraîné (M3b) | 03c | pas d'amélioration démontrée : MAE de validation 0,366 (M3) et 0,367 (M3b), contre 0,367 pour M0 + `a_un_article` |
| 4a. Graphe jeux - créateurs | 04a | 1 661 nœuds (1 006 jeux, 454 auteurs, 201 éditeurs) et 2 178 liens ; 23 % des jeux sont dans le graphe |
| 4b. Mesures du graphe (M4) | 04b | pas d'amélioration démontrée : MAE de validation 0,368, comme M0 |
| 4c. Gephi et communautés | 04c | 163 communautés (modularité 0,868) ; elles n'améliorent pas la prédiction |
| 5. Comparaison, ablation, ouverture du test | 05 | modèle final (M0 + texte + graphe) : MAE de test 0,374, contre 0,380 pour M0 ; pas d'amélioration démontrée |

## Résultats

### Validation croisée et validation

Les blocs sont les mêmes pour tous les modèles. À partir du 03a, la validation croisée regroupe aussi les jeux qui partagent un article ou un texte presque identique : M0 y fait 0,373 ± 0,014, contre 0,375 ± 0,010 au notebook 01. Une case vide veut dire que le chiffre n'est pas calculé.

| Modèle | Variables | Algorithme | CV (MAE, moyenne ± écart-type) | MAE validation | R² validation | MAE validation, 118 jeux avec texte |
|---|---|---|---|---|---|---|
| Référence naïve | aucune | toujours la médiane | | 0,550 | −0,001 | |
| M0 | Kaggle (90) | régression linéaire | 0,373 ± 0,014 | 0,368 | 0,534 | 0,355 |
| M0 + `a_un_article` | Kaggle + présence d'un article (91) | régression linéaire ou Ridge | 0,371 ± 0,014 | 0,367 | 0,537 | 0,355 |
| M1 (TF-IDF + PCA, 100 axes) | Kaggle + texte (191) | régression linéaire | 0,367 ± 0,017 | 0,368 | 0,543 | 0,369 |
| M1 (TF-IDF complet, 3 481 racines) | Kaggle + texte (3 572) | Ridge | 0,365 ± 0,016 | 0,363 | 0,545 | 0,342 |
| M2 (Doc2Vec, 50 dimensions) | Kaggle + texte (141) | régression linéaire | 0,369 ± 0,016 | 0,367 | 0,540 | 0,355 |
| M3 (BERT tel quel, 384 dimensions) | Kaggle + texte (475) | Ridge | 0,369 ± 0,015 | 0,366 | 0,539 | 0,357 |
| M3b (BERT réentraîné) | Kaggle + texte (92) | Ridge | 0,371 ± 0,014 | 0,367 | 0,537 | 0,355 |
| M4 (mesures du graphe) | Kaggle + graphe (96) | régression linéaire | 0,370 ± 0,013 | 0,368 | 0,537 | |
| Modèle final (M0 + TF-IDF complet + graphe) | Kaggle + texte + graphe (3 578) | Ridge | 0,364 ± 0,013 | 0,363 | 0,546 | |

Trois jeux sur quatre n'ont aucune donnée web : un effet du texte ou du graphe se voit donc mal dans ces moyennes. Le tableau suivant ne garde que les jeux d'entraînement qui ont un texte, ou ceux du graphe. Chaque jeu est prédit par un modèle qui ne l'a pas vu. Un gain positif veut dire que le modèle se trompe moins que sa référence, et il n'est pas démontré si l'intervalle contient 0.

| Modèle | Comparé à | Jeux | Gain (points de note) | Intervalle à 95 % |
|---|---|---|---|---|
| M1 (TF-IDF + PCA) | M0 + `a_un_article` | 501 avec texte | −0,002 | de −0,023 à +0,019 |
| M1 (TF-IDF complet) | M0 + `a_un_article` | 501 avec texte | +0,009 | de −0,008 à +0,025 |
| M2 (Doc2Vec) | M0 + `a_un_article` | 501 avec texte | −0,002 | de −0,015 à +0,011 |
| M3 (BERT tel quel) | M0 + `a_un_article` | 501 avec texte | 0,000 | de −0,012 à +0,012 |
| M3b (BERT réentraîné) | M0 + `a_un_article` | 501 avec texte | −0,001 | de −0,003 à +0,001 |
| M4 (mesures du graphe) | M0 | 645 du graphe | +0,010 | de −0,001 à +0,020 |

### Test (862 jeux, notebook 05, étape 6)

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Référence naïve | 0,5875 | 0,7714 | −0,0117 |
| M0 | 0,3805 | 0,4962 | 0,5814 |
| Modèle final (M0 + TF-IDF complet + graphe) | 0,3737 | 0,4880 | 0,5950 |

Le modèle final gagne 0,0068 point sur M0 (intervalle à 95 % : de −0,0008 à +0,0144). C'est proche de son gain en validation croisée (0,0084) et sur la validation (0,0057).

### Lecture

- **Les colonnes Kaggle font presque tout.** Sur le test, elles font passer l'erreur de 0,587 (référence naïve) à 0,380. L'année de sortie, la complexité et les mécaniques comptent le plus (05, étape 5).
- **Le web ajoute très peu.** Sur le test, le gain du modèle final est deux fois plus petit que l'écart-type de M0 (0,014), et son intervalle contient 0 : ce n'est pas une amélioration démontrée. En validation croisée, l'intervalle reste au-dessus de 0 (de +0,004 à +0,013), mais le gain ne vaut que 2 % de l'erreur de M0 (05, étape 3).
- **Le texte dit quelque chose du jeu, mais il n'améliore pas la prédiction de façon démontrée.** Avec M1, les vrais textes font mieux que des textes mélangés entre les jeux (+0,042 ; 03a, étape 8). BERT réentraîné, utilisé seul, fait mieux que la médiane (0,515 contre 0,658 ; 03c, étape 8). Cette information recoupe probablement les colonnes Kaggle. Et avec 501 textes, un gain plus petit qu'environ 0,02 point nous échapperait (03a).
- **Pour le graphe, savoir qu'un jeu y figure suffit.** M0 + `graphe_present` fait aussi bien que M0 avec les cinq mesures du graphe (0,369 contre 0,370 en validation croisée ; 05, étape 3). Les communautés n'améliorent pas la prédiction non plus (04c).
- **Limites.** Trois jeux sur quatre n'ont aucune donnée web, une partie des créateurs vient de Wikidata en décembre 2026, et nos conclusions ne valent que pour des jeux d'au moins 500 votes.
