# Les données du projet

**Ce dossier ne contient aucun fichier de données, et c'est volontaire** (cours de Data Science MLSMM2151, chapitre 2.4). Le dépôt contient le code qui va chercher les données, jamais les données elles-mêmes. Le `.gitignore` applique cette règle.

## D'où viennent les données

| Données | Source | Licence | Comment on les obtient |
|---|---|---|---|
| Jeux BoardGameGeek (`bgg_dataset.csv`) | [Kaggle, andrewmvd/board-games](https://www.kaggle.com/datasets/andrewmvd/board-games), collecte BGG de février 2021 | CC BY 4.0 | `donnees.charger_bgg()` le télécharge via `kagglehub` |
| Correspondance ID BGG → article, auteurs, éditeurs | Wikidata (API SPARQL, propriétés P2339, P287, P178, P123) | CC0 | notebook 02 |
| Texte, liens et encadré des articles | Wikipedia anglais (API MediaWiki : la révision en vigueur le 28 février 2021) | CC BY-SA 4.0 | notebook 02 |
| Identifiant Wikidata des pages citées par les articles (auteurs, éditeurs, autres jeux) | Wikipedia anglais (API MediaWiki : version du jour) | CC0 | notebook 02c |

Si le téléchargement Kaggle échoue, on peut télécharger le CSV à la main sur Kaggle et le déposer dans `raw/` (sur un PC) ou dans `MyDrive/web_mining_bgg/raw/` (sur Colab).

## Les dates des données

- **Notes BoardGameGeek** : collecte de février 2021 (jeu de données Kaggle). Quand `kagglehub` télécharge le fichier, `donnees.charger_bgg()` écrit `raw/bgg_dataset_provenance.txt` : le nom du jeu de données, le dossier source (qui contient la version Kaggle) et la date de la copie.
- **Articles Wikipedia** : chaque article est lu **tel qu'il était le 28 février 2021 à 23:59:59 UTC** (`wiki.DATE_REFERENCE`), la date des notes. Pour chaque article, `wiki_revisions.csv` garde l'identifiant de la révision (`revid`), sa date, le titre final après redirection et la date du téléchargement (le 15 décembre 2026 pour nos fichiers) : le corpus peut être reconstruit à l'identique (`https://en.wikipedia.org/w/index.php?oldid=<revid>`).
- **Wikidata** (liaison des jeux, auteurs, éditeurs) : version du jour, interrogée à chaque exécution du notebook 02. Il a été exécuté le 15 décembre 2026 (ce sont les résultats qu'il affiche), puis le 16 décembre (ce sont nos fichiers), dates en UTC. Les deux exécutions donnent les mêmes nombres de jeux, d'articles, d'auteurs et d'éditeurs. C'est une limite, expliquée dans le README principal : 392 des 1 006 jeux du graphe n'y sont que grâce à cette version de décembre 2026.
- **Identifiants Wikidata des pages citées** : demandés à Wikipedia, dans sa version du jour, quand le notebook 02c tourne (le 23 décembre 2026 pour nos fichiers). Ils servent seulement à reconnaître une même personne ou un même jeu écrits de deux façons. Les liens entre les jeux, eux, viennent bien des articles de février 2021.

## Où vivent les fichiers que nous créons

- **Sur Colab** : dans le Google Drive, dossier `MyDrive/web_mining_bgg/` (monté automatiquement par la première cellule de chaque notebook). Ils survivent à la fin de la session.
- **Sur un PC** : dans ce dossier `data/`, sous `raw/` et `processed/`, ignorés par git.

| Fichier | Créé par | Contenu |
|---|---|---|
| `raw/bgg_dataset.csv` | 01 | fichier Kaggle d'origine |
| `raw/bgg_dataset_provenance.txt` | 01 | provenance et date de la copie du fichier Kaggle (seulement si `kagglehub` l'a téléchargé) |
| `processed/split.csv` | 01 | groupe et bloc de chaque jeu : `train`, `validation` ou `test` (découpage par groupes, graine 42, donc recréé à l'identique si on le supprime) |
| `processed/population.csv` | 01 | les 4 298 jeux étudiés (ID, nom, année, groupe, bloc) |
| `raw/wiki_api_2021-02-28/` | 02 | cache des articles téléchargés : un `.json` par titre (révision trouvée) et un `.html` par révision |
| `processed/games_web.csv` | 02 | correspondance jeu ↔ Wikidata ↔ Wikipedia ; `has_wikipedia` (un article existe aujourd'hui) et `has_wikipedia_at_date` (il existait le 28 février 2021) |
| `processed/wiki_articles.json` | 02 | texte (description / réception), sections, liens et révision de chaque article |
| `processed/wiki_revisions.csv` | 02 | pour chaque article demandé : révision téléchargée, sa date, titre final, redirection suivie, date du téléchargement |
| `processed/people.csv` | 02 | auteurs et éditeurs des deux sources (Wikidata et encadré), avec leur identifiant, leur ordre et leur lien |
| `processed/collection_errors.csv` | 02 | articles qui n'ont pas pu être téléchargés |
| `processed/textes_proches.csv` | 02b | paires de jeux dont les textes sont identiques ou presque (similarité cosinus > 0,9) |
| `processed/reeditions_croisees.csv` | 02b | jeux de validation et de test dont le texte est (presque) celui d'un jeu d'entraînement |
| `processed/people_propre.csv` | 02c | auteurs et éditeurs nettoyés (clé, nom affiché, identifiant Wikidata) : entrée du graphe |
| `processed/liens_jeux.csv` | 02c | liens entre articles de jeux, redirections résolues |
| `processed/features_tfidf.csv` | 03a | les 100 axes de la PCA du TF-IDF pour chaque jeu, appris sur tout l'entraînement : à ne pas réutiliser en validation croisée (le 05 réapprend le TF-IDF dans son pipeline) |
| `processed/doc2vec_grille.csv` | 03b | erreur des 24 réglages de Doc2Vec en validation croisée ; relu s'il existe, à supprimer pour refaire le calcul (plus d'une heure) |
| `processed/features_doc2vec.csv` | 03b | les 50 dimensions Doc2Vec de chaque jeu, apprises sur tout l'entraînement (même remarque que pour le TF-IDF) |
| `processed/features_bert.csv` | 03c | les 384 dimensions de BERT tel quel (`all-MiniLM-L6-v2`) pour chaque jeu |
| `processed/graphe.graphml` et `processed/graphe.gexf` | 04a | le graphe des jeux, des auteurs et des éditeurs, dans deux formats ; le `.graphml` est relu par les notebooks 04b et 04c |
| `processed/features_graphe.csv` | 04b | les cinq mesures de chaque jeu dans le graphe : centralité de degré, proximité, intermédiarité, PageRank, taille du morceau de graphe ; relu par les notebooks 04c et 05 |
| `processed/graphe_gephi.gexf` | 04c | le même graphe, avec le PageRank et la communauté de chaque nœud, à ouvrir dans Gephi |
| `processed/graphe_gephi.png` | à la main, dans Gephi | l'image du graphe, affichée dans le notebook 04c |
| `processed/features_communautes.csv` | 04c | le numéro de la communauté de chaque jeu, et une colonne 0/1 pour chacune des 12 communautés testées comme variables |

Les fichiers `features_...csv` ont une ligne par jeu étudié (4 298). Les cases sont vides pour un jeu sans texte (`tfidf`, `doc2vec`, `bert`) ou absent du graphe (`graphe`, et le numéro dans `communautes`).

L'ancien cache `raw/wiki_html/` (pages du site, version du jour) n'est plus utilisé : il peut être gardé pour mémoire ou supprimé.
