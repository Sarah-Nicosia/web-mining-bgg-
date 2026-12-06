# Les données du projet

**Ce dossier ne contient aucun fichier de données, et c'est volontaire** (cours de Data Science MLSMM2151, chapitre 2.4). Le dépôt contient le code qui va chercher les données, jamais les données elles-mêmes. Le `.gitignore` applique cette règle.

## D'où viennent les données

| Données | Source | Licence | Comment on les obtient |
|---|---|---|---|
| Jeux BoardGameGeek (`bgg_dataset.csv`) | [Kaggle, andrewmvd/board-games](https://www.kaggle.com/datasets/andrewmvd/board-games), collecte BGG de février 2021 | CC BY 4.0 | `donnees.charger_bgg()` le télécharge via `kagglehub` |
| Correspondance ID BGG → article, auteurs, éditeurs | Wikidata (API SPARQL, propriétés P2339, P287, P178, P123) | CC0 | notebook 02 |
| Texte et liens des articles | Wikipedia anglais (pages HTML) | CC BY-SA 4.0 | notebook 02 |

Si le téléchargement Kaggle échoue, téléchargez le CSV à la main sur Kaggle et déposez-le dans `raw/` (sur votre PC) ou dans `MyDrive/web_mining_bgg/raw/` (sur Colab).

## Où vivent les fichiers que nous créons

- **Sur Colab** : dans votre Google Drive, dossier `MyDrive/web_mining_bgg/` (monté automatiquement par la première cellule de chaque notebook). Ils survivent à la fin de la session.
- **Sur votre PC** : dans ce dossier `data/`, sous `raw/` et `processed/`, ignorés par git.

| Fichier | Créé par | Contenu |
|---|---|---|
| `raw/bgg_dataset.csv` | 01 | fichier Kaggle d'origine |
| `processed/split.csv` | 01 | bloc de chaque jeu : `train`, `validation` ou `test` (graine 42, donc recréé à l'identique si on le supprime) |
| `processed/population.csv` | 01 | les 4 298 jeux étudiés (ID, nom, année, bloc) |
| `raw/wiki_html/` | 02 | cache des pages Wikipedia téléchargées |
| `processed/games_web.csv` | 02 | correspondance jeu ↔ Wikidata ↔ Wikipedia |
| `processed/wiki_articles.json` | 02 | texte (description / réception), sections et liens de chaque article |
| `processed/people.csv` | 02 | auteurs et éditeurs, avec leur source |
| `processed/collection_errors.csv` | 02 | pages qui n'ont pas pu être téléchargées |

⚠️ Le contenu de Wikipedia change avec le temps : `wiki_articles.json` est un **instantané** daté du jour de la collecte. Notez cette date dans le rapport.
