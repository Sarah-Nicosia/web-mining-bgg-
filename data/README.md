# Les données du projet

**Ce dossier ne contient aucun fichier de données, et c'est volontaire** (cours de Data Science MLSMM2151, chapitre 2.4). Le dépôt contient le code qui va chercher les données, jamais les données elles-mêmes. Le `.gitignore` applique cette règle.

## D'où viennent les données

| Données | Source | Licence | Comment on les obtient |
|---|---|---|---|
| Jeux BoardGameGeek (`bgg_dataset.csv`) | [Kaggle, andrewmvd/board-games](https://www.kaggle.com/datasets/andrewmvd/board-games), collecte BGG de février 2021 | CC BY 4.0 | `donnees.charger_bgg()` le télécharge via `kagglehub` |
| Correspondance ID BGG → article, auteurs, éditeurs | Wikidata (API SPARQL, propriétés P2339, P287, P178, P123) | CC0 | notebook 02 |
| Texte, liens et encadré des articles | Wikipedia anglais (API MediaWiki : la révision en vigueur le 28 février 2021) | CC BY-SA 4.0 | notebook 02 |

Si le téléchargement Kaggle échoue, téléchargez le CSV à la main sur Kaggle et déposez-le dans `raw/` (sur votre PC) ou dans `MyDrive/web_mining_bgg/raw/` (sur Colab).

## Les dates à citer dans le rapport

- **Notes BoardGameGeek** : collecte de février 2021 (jeu de données Kaggle). Quand `kagglehub` télécharge le fichier, `donnees.charger_bgg()` écrit `raw/bgg_dataset_provenance.txt` : le nom du jeu de données, le dossier source et la date de la copie. Notez dans le rapport la version Kaggle utilisée.
- **Articles Wikipedia** : chaque article est lu **tel qu'il était le 28 février 2021 à 23:59:59 UTC** (`wiki.DATE_REFERENCE`), la date des notes. Pour chaque article, `wiki_revisions.csv` garde l'identifiant de la révision (`revid`), sa date, le titre final après redirection et la date du téléchargement : le corpus peut être reconstruit à l'identique (`https://en.wikipedia.org/w/index.php?oldid=<revid>`).
- **Wikidata** (liaison des jeux, auteurs, éditeurs) : interrogé le jour où le notebook 02 tourne : pour nos fichiers, le 15 décembre 2026 (UTC), la date des téléchargements notée dans `wiki_revisions.csv` (même exécution).

## Où vivent les fichiers que nous créons

- **Sur Colab** : dans votre Google Drive, dossier `MyDrive/web_mining_bgg/` (monté automatiquement par la première cellule de chaque notebook). Ils survivent à la fin de la session.
- **Sur votre PC** : dans ce dossier `data/`, sous `raw/` et `processed/`, ignorés par git.

| Fichier | Créé par | Contenu |
|---|---|---|
| `raw/bgg_dataset.csv` | 01 | fichier Kaggle d'origine |
| `raw/bgg_dataset_provenance.txt` | 01 | provenance et date de la copie du fichier Kaggle |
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
| `processed/features_tfidf.csv` | 03a | variables TF-IDF + SVD de chaque jeu |

L'ancien cache `raw/wiki_html/` (pages du site, version du jour) n'est plus utilisé : il peut être gardé pour mémoire ou supprimé.
