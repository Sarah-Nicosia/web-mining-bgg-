# Projet Web Mining (MLSMM2153) : prédire la note d'un jeu de société

**Question** : peut-on mieux prédire la note moyenne d'un jeu de société sur BoardGameGeek en ajoutant de l'information trouvée en ligne (Wikipedia, Wikidata) ?

- **Données** : [Board Games (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/board-games), données BoardGameGeek collectées en février 2021.
- **Cible** : `Rating Average` (régression). **Métrique principale** : MAE (RMSE et R² en complément).
- **Population** : jeux notés par au moins 500 utilisateurs (4 298 jeux).

## Structure du dépôt

```
├── data/
│   └── README.md                  # d'où viennent les données (aucun fichier de données ici)
├── notebooks/
│   ├── 01_exploration_baseline.ipynb
│   ├── 02_collecte_web.ipynb
│   ├── 03a_tfidf.ipynb             # A : prétraitement commun + TF-IDF
│   ├── 03b_doc2vec.ipynb           # B : à venir
│   ├── 03c_bert.ipynb              # C : à venir
│   ├── 04a_graphe.ipynb            # C : à venir
│   ├── 04b_mesures.ipynb           # B : à venir
│   ├── 04c_gephi.ipynb             # A : à venir
│   └── 05_comparaison.ipynb        # A : à venir
├── src/
│   ├── donnees.py  # où vivent les données (Drive sur Colab, data/ en local), téléchargement Kaggle
│   ├── bgg.py      # nettoyage, découpage, variables, modèle, métriques (partagés par tous les notebooks)
│   ├── texte.py    # prétraitement commun du texte (TF-IDF et Doc2Vec)
│   └── wiki.py     # collecte Wikidata (SPARQL) + scraping Wikipedia (requests + BeautifulSoup)
├── results/        # scores de chaque modèle (petits JSON)
├── requirements.txt
└── .gitignore      # aucune donnée versionnée
```

## Reproduire les analyses

**Sur Google Colab (recommandé)** :
1. Ouvrir un notebook depuis GitHub dans Colab.
2. La première cellule clone le code depuis ce dépôt et monte votre Google Drive : les données vivent dans `MyDrive/web_mining_bgg/`.
3. Lancer les notebooks **dans l'ordre** (01 → 05), chacun avec « Exécution > Tout exécuter ».

**Sur votre PC** : `pip install -r requirements.txt`, puis lancer les notebooks depuis le dossier `notebooks/` ; les données sont écrites dans `data/`.

Avant le notebook 02 : mettre une adresse e-mail de contact dans `HEADERS` (fichier `src/wiki.py`).

## Protocole de comparaison

Il suit le cours de Data Science (MLSMM2151, chapitres 4 et 5).

- **Trois blocs**, fixés une fois pour toutes (graine 42) : **entraînement** 64 %, **validation** 16 %, **test** 20 %. Le test est fermé à clé et ouvert une seule fois, dans le notebook 05.
- **Référence naïve** : toujours répondre la note médiane de l'entraînement.
- **Même algorithme** pour tous les modèles (`HistGradientBoostingRegressor`), **même grille** d'hyperparamètres, réglée par validation croisée à 5 blocs sur l'entraînement (`GridSearchCV`).
- Les modèles sont **comparés sur la validation**, et la validation croisée est annoncée avec sa moyenne **et** son écart-type : un gain plus petit que cet écart-type n'est pas une amélioration.
- Seul le jeu de variables change. `BGG Rank`, `Users Rated` et `Owned Users` sont exclues (fuite de données).

## Avancement

| Étape | Notebook | Statut | Résultat (validation) |
|---|---|---|---|
| Référence naïve (médiane) | 01 | ✅ | MAE 0,539 |
| 1. Modèle de base M0 (Kaggle, régression linéaire) | 01 | ✅ | MAE 0,399 (CV 0,408 ± 0,011), R² 0,46 |
| 2. Collecte Wikidata + Wikipedia | 02 | ✅ code prêt, à exécuter sur Colab | couverture à mesurer |
| 3a. Prétraitement commun + TF-IDF (M1) | 03a | ✅ code prêt, à exécuter après le 02 | |
| 3b-c. Doc2Vec (M2), BERT + fine-tuning (M3) | 03b, 03c | à faire | |
| 4. Link Analysis (graphe, mesures, Gephi) | 04a-c | à faire | |
| 5. Comparaison, ablation, ouverture du test | 05 | à faire | |
