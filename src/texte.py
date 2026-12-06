"""
Prétraitement commun du texte (personne A) : utilisé par TF-IDF (A) et Doc2Vec (B).

On suit exactement les quatre étapes de l'exercice 6 du cours de Web Mining :
1. mettre en minuscules et découper en mots (tokenisation) ;
2. garder seulement les mots faits de lettres, et retirer les mots vides
   (stopwords : the, is, with...) ;
3. réduire chaque mot à sa racine (stemming : players -> player, building -> build) ;
4. tout enchaîner dans une seule fonction, `preprocess`.

BERT (personne C) n'utilise PAS ce prétraitement : il lit le texte brut,
car il a besoin des phrases complètes pour comprendre le contexte.
"""

import json
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ressources nltk (téléchargées une seule fois, ensuite c'est instantané)
for ressource in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(ressource, quiet=True)

STOPWORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()


def tokenize(text):
    """Étape 1 : texte en minuscules, découpé en tokens."""
    return nltk.word_tokenize(text.lower())


def is_useful(token):
    """Étape 2 : un token est utile s'il n'a que des lettres et n'est pas un mot vide."""
    return token.isalpha() and token not in STOPWORDS


def preprocess(text):
    """Étapes 1 à 4 : la liste des racines des tokens utiles d'un texte."""
    return [stemmer.stem(token) for token in tokenize(text) if is_useful(token)]


def charger_textes(dossier_processed, ids):
    """Renvoie un DataFrame (id, text) pour les jeux demandés.

    `text` = la partie DESCRIPTION de l'article Wikipedia (introduction,
    règles...). Les sections Reception / Awards sont exclues : elles décrivent
    le succès du jeu, donc contiennent en partie la réponse (fuite).
    Un jeu sans article reçoit un texte vide.
    """
    with open(Path(dossier_processed) / "wiki_articles.json", encoding="utf-8") as f:
        articles = {a["id"]: a["text_description"] for a in json.load(f)}
    return pd.DataFrame({"id": list(ids), "text": [articles.get(i, "") or "" for i in ids]})
