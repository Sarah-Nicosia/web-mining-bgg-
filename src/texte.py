"""
Prétraitement commun du texte (personne A) : utilisé par TF-IDF (A) et Doc2Vec (B).

On suit exactement les quatre étapes de l'exercice 6 du cours de Web Mining :
1. mettre en minuscules et découper en mots (tokenisation) ;
2. garder seulement les mots faits de lettres, et retirer les mots vides
   (stopwords : the, is, with...) ;
3. réduire chaque mot à sa racine (stemming : players -> player, building -> build) ;
4. tout enchaîner dans une seule fonction, `preprocess`.

Avant le prétraitement, on retire de la description les phrases qui parlent du
SUCCÈS du jeu : prix, nominations, ventes, critiques, popularité, BoardGameGeek
(notebook 02b, étape 3.2). Elles décrivent le succès du jeu et non le jeu, ce que
notre scénario exclut (comme le nombre de votes) ; une mention du classement
BoardGameGeek est même une fuite, car ce classement est calculé à partir des notes.

BERT (personne C) n'utilise PAS ces quatre étapes : il lit des phrases entières,
car il a besoin du contexte. Les phrases de succès sont retirées pour lui aussi.

Les 17 articles qui ne portent pas sur le jeu (wiki.ARTICLES_HORS_SUJET,
vérification à la main du notebook 02) reçoivent un texte vide.
"""

import json
import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from . import wiki

# Ressources nltk : téléchargées seulement si elles manquent (une seule fois)
for ressource, chemin in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                          ("stopwords", "corpora/stopwords")]:
    try:
        nltk.data.find(chemin)
    except (LookupError, OSError):   # OSError : nltk 3.8.1 ne connaît pas encore punkt_tab
        nltk.download(ressource, quiet=True)

STOPWORDS = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Phrases qui annoncent le succès du jeu : prix et nominations (Spiel des Jahres,
# « award(s) », « nominated »...), ventes et exemplaires vendus, critiques (« reviews »,
# « praised », « critics »), popularité (« popular », « popularity », « the success
# of ») et BoardGameGeek. Le notebook 02b (étape 3.2) compte les phrases retirées.
# La liste retire aussi des phrases de règles ou d'histoire (« award points », « a popular
# variant ») : c'est accepté, car une phrase retirée à tort enlève un peu de texte
# sans créer de fuite. En lisant des phrases à la main, on a fait deux corrections :
# - « \bnominat » (début de mot) : sans la limite de mot, le motif attrapait aussi
#   « denominations » (les billets du Monopoly...) ;
# - les critiques, la popularité, « sales » et l'Essen Feather ont été ajoutés : c'était
#   la plupart des phrases de succès qui passaient à travers le premier motif.
SUCCES = re.compile(
    r"spiel des jahres|kennerspiel|deutscher spiele ?preis|golden geek|as d['’]or|essen feather|"
    r"origins award|mensa select|international gamers award|\bawards?\b|\bnominat|"
    r"acclaim|\bprais\w*|\bcritics?\b|\breview(?:s|ed|ers?)?\b|\bpopular\w*|"
    r"\bsuccess of\b|commercial(?:ly)? success|best[- ]?sell|\bsold\b|\bcopies\b|\bsales\b|"
    r"boardgamegeek|\bbgg\b",
    flags=re.IGNORECASE,
)


def decouper_phrases(texte):
    """Découpe un texte en phrases (après . ! ou ? suivi d'un espace)."""
    return [p for p in re.split(r"(?<=[.!?])\s+", texte) if p]


def phrases_de_succes(texte):
    """Les phrases d'un texte qui parlent du succès du jeu (motif SUCCES)."""
    return [p for p in decouper_phrases(texte) if SUCCES.search(p)]


def retirer_phrases_succes(texte):
    """Le texte sans les phrases qui parlent du succès du jeu."""
    return " ".join(p for p in decouper_phrases(texte) if not SUCCES.search(p))


def tokenize(text):
    """Étape 1 : texte en minuscules, découpé en tokens."""
    return nltk.word_tokenize(text.lower())


def is_useful(token):
    """Étape 2 : un token est utile s'il n'a que des lettres et n'est pas un mot vide."""
    return token.isalpha() and token not in STOPWORDS


def preprocess(text):
    """Étapes 1 à 4 : la liste des racines des tokens utiles d'un texte."""
    return [stemmer.stem(token) for token in tokenize(text) if is_useful(token)]


def charger_textes(dossier_processed, ids, sans_succes=True, avec_reception=False, sans_hors_sujet=True):
    """Renvoie un DataFrame (id, text) pour les jeux demandés.

    `text` = la partie DESCRIPTION de l'article Wikipedia (introduction,
    règles...). Les sections Reception / Awards sont exclues : elles décrivent
    le succès du jeu, pas le jeu (voir plus haut).
    Un jeu sans article reçoit un texte vide.

    - sans_succes=True (par défaut) : on retire aussi de la description les phrases
      qui parlent du succès (décision du 02b) ;
    - avec_reception=True : on AJOUTE la partie réception. Ce n'est PAS un modèle
      utilisable : c'est un « contrôle positif » (notebook 03a), pour vérifier que la
      méthode voit un effet quand le texte contient la réponse ;
    - sans_hors_sujet=True (par défaut) : les articles qui ne portent pas sur le jeu
      (wiki.ARTICLES_HORS_SUJET, décision du 02) reçoivent un texte vide, comme un jeu
      sans article.
    """
    with open(Path(dossier_processed) / "wiki_articles.json", encoding="utf-8") as f:
        articles = {a["id"]: a for a in json.load(f)}
    textes = []
    for i in ids:
        article = articles.get(i)
        if article is None or (sans_hors_sujet and i in wiki.ARTICLES_HORS_SUJET):
            textes.append("")
            continue
        texte = article.get("text_description") or ""
        if sans_succes:
            texte = retirer_phrases_succes(texte)
        if avec_reception:
            texte = (texte + " " + (article.get("text_reception") or "")).strip()
        textes.append(texte)
    return pd.DataFrame({"id": list(ids), "text": textes})
