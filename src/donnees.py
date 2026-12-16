"""
Où vivent les données du projet.

Règle du cours de Data Science (MLSMM2151, chapitre 2.4) :
le dépôt contient le CODE qui va chercher les données, jamais les DONNÉES.
Le .gitignore applique cette règle : aucun CSV ni JSON de data/ n'est versionné.

- Le fichier Kaggle est téléchargé depuis Kaggle (kagglehub), ou lu
  depuis votre Google Drive si vous l'y avez déposé.
- Les fichiers que nous créons (partition, textes Wikipedia, graphe...)
  sont écrits dans votre Google Drive sur Colab, dans data/ sur votre PC.
"""

import shutil
from datetime import date
from pathlib import Path

import pandas as pd

KAGGLE_DATASET = "andrewmvd/board-games"
NOM_FICHIER = "bgg_dataset.csv"
DOSSIER_DRIVE = Path("/content/drive/MyDrive/web_mining_bgg")


def dossier_donnees():
    """Dossier de travail : Google Drive s'il est monté (Colab), sinon ../data."""
    if Path("/content/drive/MyDrive").exists():
        dossier = DOSSIER_DRIVE
    else:
        dossier = Path(__file__).resolve().parent.parent / "data"
    (dossier / "raw").mkdir(parents=True, exist_ok=True)
    (dossier / "processed").mkdir(parents=True, exist_ok=True)
    return dossier


def chemin_bgg():
    """Renvoie le chemin du fichier Kaggle, en le téléchargeant si nécessaire.

    Ordre de recherche :
      1. data/raw/ (ou le dossier raw/ du Drive) : déjà téléchargé ;
      2. Kaggle, via kagglehub (jeu public : aucun compte nécessaire en principe).
    """
    cible = dossier_donnees() / "raw" / NOM_FICHIER
    if cible.exists():
        return cible

    try:
        import kagglehub
        dossier_kaggle = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        source = next(dossier_kaggle.rglob("*.csv"))
        shutil.copy(source, cible)
        # kagglehub prend la dernière version du jeu Kaggle : on note laquelle (le chemin
        # contient « versions/N ») pour pouvoir l'écrire dans data/README.md
        provenance = f"{KAGGLE_DATASET} | {source} | copié le {date.today().isoformat()}\n"
        (cible.parent / "bgg_dataset_provenance.txt").write_text(provenance, encoding="utf-8")
        print("Jeu Kaggle téléchargé :", provenance.strip())
        return cible
    except Exception as erreur:
        raise FileNotFoundError(
            f"Impossible de télécharger le jeu Kaggle ({erreur}).\n"
            f"Téléchargez-le à la main sur https://www.kaggle.com/datasets/{KAGGLE_DATASET} "
            f"et déposez {NOM_FICHIER} dans : {cible.parent}"
        ) from erreur


def charger_bgg():
    """Lit le CSV Kaggle : séparateur ';' et virgule comme séparateur décimal."""
    return pd.read_csv(chemin_bgg(), sep=";", decimal=",", encoding="utf-8-sig")
