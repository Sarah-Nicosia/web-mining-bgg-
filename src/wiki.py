"""
Collecte web : Wikidata (API SPARQL) et Wikipedia (API MediaWiki).

Outils du cours : `requests` pour télécharger, `BeautifulSoup` pour parser.

Pourquoi l'API plutôt que la page HTML du site ?
L'exercice 2 du cours de Web Mining le dit : « Websites change their HTML
regularly: a scraper that works today may break tomorrow. [...] When a website
offers an API, prefer it. » L'API MediaWiki donne en plus deux choses que la
page du site ne donne pas :
- l'article TEL QU'IL ÉTAIT à une date donnée (ici fin février 2021, la date des
  notes Kaggle) : le texte ne peut pas parler d'un succès postérieur aux notes ;
- l'identifiant de révision (revid) : le corpus peut être reconstruit à l'identique.

Règles d'accès de Wikimedia (User-Agent, rythme) : chaque requête s'identifie
avec un nom de projet et un moyen de contact (l'URL du dépôt), on attend 0,5 s
entre deux requêtes, on garde tout en cache, on réessaie plus tard en cas de
surcharge (codes 429 et 5xx, paramètre maxlag).
"""

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Wikimedia demande un User-Agent qui identifie le projet et donne un moyen de contact.
# L'URL du dépôt joue ce rôle : aucune adresse e-mail personnelle dans un dépôt public.
HEADERS = {"User-Agent": "web-mining-bgg/1.0 (https://github.com/Sarah-Nicosia/web-mining-bgg-) "
                         f"python-requests/{requests.__version__}"}

SPARQL_URL = "https://query.wikidata.org/sparql"
API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_BASE = "https://en.wikipedia.org/wiki/"
PAUSE = 0.5       # secondes entre deux requêtes : on reste poli avec le serveur
NB_ESSAIS = 4     # nouvelles tentatives en cas d'erreur passagère (429, 5xx, coupure réseau)

# Date de référence du corpus : la date des notes Kaggle (collecte BGG de février 2021).
# Le texte est lu tel qu'il était à cette date (cours DS, ch. 3 : une date de
# référence « fixe, écrite dans le code »).
DATE_REFERENCE = "2021-02-28T23:59:59Z"

# Articles qui ne portent PAS sur le jeu (vérification à la main, fin du notebook 02).
# La liaison par l'ID BoardGameGeek évite les homonymes, mais pas les redirections :
# pour ces jeux, la page reliée par Wikidata menait, en février 2021, à l'article d'un
# éditeur, d'une liste de produits, d'un livre, d'un autre jeu... ; pour Hnefatafl,
# Wikidata donne deux éléments et la règle du 02 a gardé le mauvais. Ces textes ne
# décrivent pas le jeu : texte.charger_textes leur donne un texte vide (le jeu compte
# comme un jeu sans article), le 02b les écarte dès le chargement, et le 02c ne garde
# ni les auteurs et éditeurs de leur encadré ni leurs liens. Les articles d'une autre
# ÉDITION ou d'une SÉRIE du même jeu sont gardés : ils décrivent un jeu très proche.
ARTICLES_HORS_SUJET = {
    249259: "War Chest -> Community Chest (organization) : une association de collecte de fonds",
    30618: "Eat Poop You Cat -> Telephone game : un autre jeu (le jeu du téléphone)",
    139030: "Mascarade -> Bruno Faidutti : l'auteur",
    193621: "Joking Hazard -> Cyanide & Happiness : une bande dessinée en ligne",
    759: "Turning Point: Stalingrad -> Avalon Hill : l'éditeur",
    1770: "Aliens -> List of Alien, Predator, and Alien vs. Predator games : une liste de jeux",
    2290: "Good & Bad Ghosts -> List of Milton Bradley Company products : une liste de produits",
    1452: "Mhing -> Mahjong : un autre jeu",
    3086: "The Omega Virus -> List of Milton Bradley Company products : une liste de produits",
    696: "The Big Idea -> Cheapass Games : l'éditeur",
    279: "The Very Clever Pipe Game -> Cheapass Games : l'éditeur",
    1549: "Password -> Password (disambiguation) : une page d'homonymie",
    1489: "Deadwood Studios USA -> Cheapass Games : l'éditeur",
    4168: "Blitzkrieg -> Avalon Hill : l'éditeur",
    6552: "Cashflow 101 -> Rich Dad Poor Dad : un livre",
    4040: "Tri-Ominos -> Pressman Toy Corporation : l'éditeur",
    2932: "Hnefatafl -> Fidchell : un autre jeu (mauvais choix entre deux éléments Wikidata)",
}

# Sections qui décrivent le SUCCÈS du jeu (prix, ventes, critiques), et non le jeu :
# notre scénario les exclut, et une note ou un classement BoardGameGeek cité serait
# une fuite. On les garde à part (text_reception), hors des modèles.
RECEPTION_KEYWORDS = ["reception", "award", "accolade", "review", "sales", "legacy", "honors", "honours"]
MOTIF_RECEPTION = re.compile(r"\b(?:reception|awards?|accolades?|reviews?|sales|legacy|honou?rs?)\b")

# Sections sans intérêt pour décrire le jeu. On compare des MOTS ENTIERS, et le titre
# ne doit contenir QUE ces mots : « Resources » ou « Designer's notes » restent du texte.
SKIPPED_SECTIONS = ["see also", "references", "notes", "external links", "further reading", "bibliography", "sources"]
MOTS_SECTIONS_IGNOREES = {"see", "also", "reference", "references", "note", "notes", "external", "link",
                          "links", "further", "reading", "bibliography", "source", "sources", "citations",
                          "footnotes", "works", "cited", "explanatory"}


# --------------------------------------------------------------------------
# 0. Télécharger poliment : nouvelles tentatives et pause
# --------------------------------------------------------------------------
def _get(url, params=None, timeout=30):
    """requests.get avec nouvelles tentatives en cas d'erreur passagère.

    Codes 429 (trop de requêtes) et 5xx (serveur surchargé) ou coupure réseau : on
    attend (la durée demandée par le serveur dans Retry-After, sinon 1, 2, 4 s...)
    puis on réessaie, jusqu'à NB_ESSAIS fois. Les autres erreurs (404...) sont levées.
    """
    attente = 1.0
    for essai in range(1, NB_ESSAIS + 1):
        try:
            reponse = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if essai == NB_ESSAIS:
                raise
            time.sleep(attente)
            attente *= 2
            continue
        if reponse.status_code in (429, 500, 502, 503, 504) and essai < NB_ESSAIS:
            delai = reponse.headers.get("Retry-After", "")
            time.sleep(float(delai) if delai.isdigit() else attente)
            attente *= 2
            continue
        reponse.raise_for_status()
        return reponse
    raise RuntimeError(f"Échec après {NB_ESSAIS} essais : {url}")


def appel_api(params):
    """Une requête à l'API MediaWiki de Wikipedia, réponse en JSON (format 2).

    `maxlag=5` : si les serveurs de Wikimedia sont en retard, l'API refuse la requête
    et demande de revenir plus tard ; on attend et on réessaie (règle des robots polis).
    """
    params = {"format": "json", "formatversion": 2, "maxlag": 5, **params}
    for essai in range(1, NB_ESSAIS + 1):
        donnees = _get(API_URL, params=params).json()
        erreur = donnees.get("error")
        if erreur is None:
            return donnees
        if erreur.get("code") == "maxlag" and essai < NB_ESSAIS:
            time.sleep(5)
            continue
        raise RuntimeError(f"Erreur de l'API Wikipedia : {erreur.get('code')} - {erreur.get('info')}")
    raise RuntimeError("API Wikipedia indisponible (maxlag)")


# --------------------------------------------------------------------------
# 1. Wikidata : relier l'ID BoardGameGeek à l'article Wikipedia
# --------------------------------------------------------------------------
def run_sparql(query):
    """Envoie une requête SPARQL à Wikidata et renvoie un DataFrame."""
    response = _get(SPARQL_URL, params={"query": query, "format": "json"}, timeout=120)
    rows = response.json()["results"]["bindings"]
    return pd.DataFrame([{key: value["value"] for key, value in row.items()} for row in rows])


QUERY_ARTICLES = """
SELECT ?item ?bgg_id ?article WHERE {
  ?item wdt:P2339 ?bgg_id .
  OPTIONAL {
    ?article schema:about ?item ;
             schema:isPartOf <https://en.wikipedia.org/> .
  }
}
"""

# P287 = « designed by » (auteur du jeu), P178 = « developer », P123 = « publisher ».
# Les noms sont demandés en anglais, puis dans le libellé multilingue (mul), en
# français et en allemand : une personne sans nom anglais n'apparaît plus sous son
# seul identifiant Q.
QUERY_PEOPLE = """
SELECT ?bgg_id ?role ?person ?personLabel WHERE {
  ?item wdt:P2339 ?bgg_id .
  { ?item wdt:P287|wdt:P178 ?person . BIND("designer" AS ?role) }
  UNION
  { ?item wdt:P123 ?person . BIND("publisher" AS ?role) }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul,fr,de". }
}
"""


def to_bgg_int(series):
    """Les IDs Wikidata sont du texte : on les convertit en entier (invalide -> NaN)."""
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def title_from_url(url):
    """'https://en.wikipedia.org/wiki/Ticket_to_Ride_(board_game)' -> 'Ticket_to_Ride_(board_game)'"""
    if not isinstance(url, str) or "/wiki/" not in url:
        return None
    return unquote(url.split("/wiki/", 1)[1])


def qid_depuis_url(url):
    """'http://www.wikidata.org/entity/Q12345' -> 'Q12345'"""
    if not isinstance(url, str):
        return None
    return url.rstrip("/").rsplit("/", 1)[-1]


# --------------------------------------------------------------------------
# 2. Wikipedia : l'article tel qu'il était à la date de référence (API)
# --------------------------------------------------------------------------
def revision_au(titre, date=DATE_REFERENCE):
    """Identifiant et date de la révision en vigueur à `date`, ou None si l'article
    n'existait pas encore. `date=None` : la version actuelle.

    D'après la documentation de l'API, rvstart, rvdir et rvlimit ne s'utilisent
    qu'avec une seule page à la fois : une requête par article.
    """
    params = {"action": "query", "prop": "revisions", "titles": titre, "redirects": 1,
              "rvprop": "ids|timestamp", "rvlimit": 1}
    if date is not None:
        params.update({"rvstart": date, "rvdir": "older"})
    page = appel_api(params)["query"]["pages"][0]
    if "revisions" not in page:
        return None   # page inexistante, ou créée après la date
    revision = page["revisions"][0]
    return {"titre": page["title"], "revid": revision["revid"], "date": revision["timestamp"]}


def html_de_revision(revid):
    """Le HTML du contenu d'une révision (le même découpage que la page du site)."""
    params = {"action": "parse", "oldid": revid, "prop": "text"}
    return appel_api(params)["parse"]["text"]


def cible_de_redirection(html):
    """Si la révision est une simple redirection (« #REDIRECT [[...]] »), le titre visé."""
    soup = BeautifulSoup(html, "html.parser")
    lien = soup.select_one(".redirectMsg a[href], .redirectText a[href]")
    if lien is None:
        return None
    titre = lien.get("title") or normalize_link(lien["href"]) or ""
    return titre.split("#")[0] or None


def _telecharger(titre, date, redirections_suivies=0):
    """Télécharge la révision de `titre` à `date` (une redirection d'époque est suivie une fois)."""
    meta = {"titre_demande": titre, "date_reference": date, "titre_final": None, "revid": None,
            "date_revision": None, "redirige_vers": None,
            "date_telechargement": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    revision = revision_au(titre, date)
    time.sleep(PAUSE)
    if revision is None:
        return meta, None
    html = html_de_revision(revision["revid"])
    time.sleep(PAUSE)
    cible = cible_de_redirection(html)
    if cible is not None:
        if redirections_suivies >= 1:
            return meta, None
        meta_cible, html_cible = _telecharger(cible, date, redirections_suivies + 1)
        meta_cible.update({"titre_demande": titre, "redirige_vers": cible})
        return meta_cible, html_cible
    meta.update({"titre_final": revision["titre"], "revid": revision["revid"],
                 "date_revision": revision["date"]})
    return meta, html


def telecharger_article(titre, cache_dir, date=DATE_REFERENCE):
    """L'article `titre` tel qu'il était à `date`, avec un cache sur disque.

    Renvoie un dictionnaire : titre demandé, titre final (après redirection),
    identifiant et date de la révision, date du téléchargement, et le HTML
    (None si l'article n'existait pas à cette date).
    Le cache garde un petit fichier .json par titre et un fichier <revid>.html par
    révision : on peut relancer le notebook sans refaire les requêtes.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    chemin_meta = cache_dir / (quote(titre, safe="") + ".json")
    if chemin_meta.exists():
        meta = json.loads(chemin_meta.read_text(encoding="utf-8"))
        if meta.get("date_reference") == date:
            if meta.get("revid") is None:
                return {**meta, "html": None}
            chemin_html = cache_dir / f"{meta['revid']}.html"
            if chemin_html.exists():
                return {**meta, "html": chemin_html.read_text(encoding="utf-8")}

    meta, html = _telecharger(titre, date)
    if html is not None:
        (cache_dir / f"{meta['revid']}.html").write_text(html, encoding="utf-8")
    chemin_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {**meta, "html": html}


def lire_article_en_cache(titre, cache_dir, date=DATE_REFERENCE):
    """Le HTML d'un article déjà téléchargé par telecharger_article (sans requête), ou None."""
    chemin_meta = Path(cache_dir) / (quote(titre, safe="") + ".json")
    if not chemin_meta.exists():
        return None
    meta = json.loads(chemin_meta.read_text(encoding="utf-8"))
    if meta.get("date_reference") != date or meta.get("revid") is None:
        return None
    chemin_html = Path(cache_dir) / f"{meta['revid']}.html"
    return chemin_html.read_text(encoding="utf-8") if chemin_html.exists() else None


def download_page(title, cache_dir):
    """Ancienne méthode (pages du site, version du jour), gardée pour mémoire.

    Le notebook 02 utilise maintenant telecharger_article (API, version datée).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (quote(title, safe="") + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8")

    response = _get(WIKI_BASE + quote(title))
    path.write_text(response.text, encoding="utf-8")
    time.sleep(PAUSE)
    return response.text


def infos_des_titres(titres, taille_lot=50):
    """Pour une liste de titres : titre final (redirections résolues) et identifiant
    Wikidata (Q...) de l'article visé. Une requête pour 50 titres.

    Renvoie un DataFrame (titre, titre_final, qid) ; titre_final vaut None si la page
    n'existe pas.
    """
    titres = [t for t in dict.fromkeys(titres) if isinstance(t, str) and t]
    lignes = []
    for debut in range(0, len(titres), taille_lot):
        lot = titres[debut:debut + taille_lot]
        reponse = appel_api({"action": "query", "prop": "pageprops", "ppprop": "wikibase_item",
                             "redirects": 1, "titles": "|".join(lot)})["query"]
        vers = {}
        for etape in reponse.get("normalized", []) + reponse.get("redirects", []):
            vers[etape["from"]] = etape["to"]
        pages = {p["title"]: p for p in reponse.get("pages", [])}
        for titre in lot:
            final = titre
            for _ in range(3):   # normalisation (« _ » -> espace) puis redirection
                final = vers.get(final, final)
            page = pages.get(final, {})
            existe = bool(page) and not page.get("missing") and not page.get("invalid")
            lignes.append({"titre": titre, "titre_final": final if existe else None,
                           "qid": page.get("pageprops", {}).get("wikibase_item") if existe else None})
        time.sleep(PAUSE)
    return pd.DataFrame(lignes, columns=["titre", "titre_final", "qid"])


# --------------------------------------------------------------------------
# 3. Lire le HTML d'un article (BeautifulSoup)
# --------------------------------------------------------------------------
def normalize_link(href):
    """Renvoie le titre de l'article visé par un lien interne, sinon None.

    On ignore les pages spéciales (File:, Category:, Help:...) qui
    contiennent ':' dans leur titre, et les ancres (#...).
    """
    if not href:
        return None
    for prefix in ("https://en.wikipedia.org/wiki/", "//en.wikipedia.org/wiki/", "/wiki/", "./"):
        if href.startswith(prefix):
            title = unquote(href[len(prefix):].split("#")[0])
            if title and ":" not in title:
                return title.replace(" ", "_")
            return None
    return None


# Zones de la page qui ne font pas partie du texte de l'article
CLASSES_IGNOREES = {"navbox", "reflist", "references", "mw-references-wrap", "hatnote", "thumb",
                    "sidebar", "metadata", "infobox", "toc", "noprint", "shortdescription"}


def _a_ignorer(tag, content):
    """Vrai si le bloc est dans une zone hors texte (tableau, encadré, liste imbriquée...)."""
    for parent in tag.parents:
        if parent is content:
            return False
        if parent.name in ("table", "figure", "li", "blockquote") or parent.get("id") == "toc":
            return True
        if CLASSES_IGNOREES & set(parent.get("class") or []):
            return True
    return False


def section_kind(name):
    """Classe un titre de section : "skip" (références, liens...), "reception" (succès du
    jeu) ou "description" (le reste, qui décrit le jeu).

    On compare des mots entiers, pas des morceaux de mots : avant, « Resources » était
    écarté parce qu'il contient « sources », et « Designer's notes » parce qu'il contient
    « notes ». Une section n'est écartée que si son titre n'est fait QUE de mots comme
    « notes », « references », « external links »...
    """
    lower = name.lower().strip()
    mots = [m for m in re.findall(r"[a-z]+", lower) if m != "and"]
    if mots and all(m in MOTS_SECTIONS_IGNOREES for m in mots):
        return "skip"
    if MOTIF_RECEPTION.search(lower):
        return "reception"
    return "description"


SUFFIXES = r",?\s*\b(?:Inc|Ltd|LLC|GmbH|Co|Corp)\b\.?"


def nettoyer_nom(texte):
    """'Filosofia (France)' -> 'Filosofia' ; 'GP, Inc.' -> 'GP'"""
    texte = re.sub(r"\(.*?\)", " ", texte)      # retire "(Germany)", "(2004)"
    texte = re.sub(r"\[.*?\]", " ", texte)      # retire les notes [1]
    texte = re.sub(SUFFIXES, " ", texte)        # retire ", Inc.", "GmbH"...
    return re.sub(r"\s+", " ", texte).strip(" ,;")


def lire_infobox(soup):
    """Une ligne par auteur ou éditeur de l'encadré (infobox).

    Chaque ligne donne : le rôle, le nom, l'ordre (0 = le premier cité) et le lien
    (titre de l'article de la personne ou de l'éditeur, None si le nom n'a pas de lien).
    1. ce qui est entre parenthèses est retiré (« (Germany) », « (2004) ») ;
    2. les noms écrits sur une même ligne sont séparés (« A, B » -> deux noms) ;
    3. un nom cliquable (un lien) compte pour une personne.
    Lecture écrite au notebook 02c, déplacée ici pour que le 02 et le 02c utilisent la même.
    """
    if isinstance(soup, str):
        soup = BeautifulSoup(soup, "html.parser")
    resultats = []
    box = soup.select_one("table.infobox")
    if box is None:
        return resultats
    for row in box.find_all("tr"):
        th, td = row.find("th"), row.find("td")
        if th is None or td is None:
            continue
        label = th.get_text(" ", strip=True).lower()
        role = "designer" if label.startswith("designer") else "publisher" if label.startswith("publisher") else None
        if role is None:
            continue
        # On découpe la case en lignes : une ligne par élément de liste <li> ou par retour à la ligne <br>
        blocs = td.find_all("li") or [td]
        lignes = [partie for bloc in blocs for partie in re.split(r"<br\s*/?>", str(bloc))]
        for partie in lignes:
            morceau = BeautifulSoup(partie, "html.parser")
            for sup in morceau.find_all("sup"):
                sup.decompose()
            # Les marques de langue des liens vers un autre Wikipedia (« Nom [fr] ») ne sont
            # pas des noms : la première version en tirait de faux noms « fr », « pl »
            for a in morceau.select("a.extiw"):
                if re.fullmatch(r"[a-z]{2,3}", a.get_text(strip=True)):
                    a.decompose()
            reste = morceau.get_text(" ", strip=True)
            noms = []
            # 1) les noms cliquables (avec un lien) : un lien = une personne
            for a in morceau.find_all("a", href=True):
                texte_lien = a.get_text(" ", strip=True)
                nom = nettoyer_nom(texte_lien)
                if nom:
                    noms.append((nom, normalize_link(a["href"])))
                reste = reste.replace(texte_lien, " ", 1)
            # 2) les noms sans lien : le texte restant, découpé aux virgules et aux "and"
            for nom in re.split(r",|;|&|\band\b", nettoyer_nom(reste)):
                nom = nom.strip()
                if nom.rstrip(".").lower() in {"jr", "sr"}:   # « Smith, Jr. » : pas une 2e personne
                    continue
                if any(c.isalpha() for c in nom):     # "(2004)" seul -> ignoré
                    noms.append((nom, None))
            for nom, lien in noms:
                resultats.append({"role": role, "name": nom, "lien": lien})
    # Un même nom cité deux fois pour un jeu n'est gardé qu'une fois, puis on numérote l'ordre
    vus, uniques = set(), []
    for r in resultats:
        cle_r = (r["role"], r["name"].lower())
        if cle_r not in vus:
            vus.add(cle_r)
            r["ordre"] = sum(1 for u in uniques if u["role"] == r["role"])
            uniques.append(r)
    return uniques


def parse_infobox(soup):
    """Les auteurs et éditeurs de l'encadré, au format {"designer": [...], "publisher": [...]}.

    Utilise la lecture corrigée (lire_infobox) : plus de faux noms comme « (Germany) »."""
    people = {"designer": [], "publisher": []}
    for ligne in lire_infobox(soup):
        people[ligne["role"]].append(ligne["name"])
    return people


def parse_article(html):
    """Extrait d'un article Wikipedia : le texte par section, les liens internes,
    et les auteurs/éditeurs de l'infobox (une ligne par nom, voir lire_infobox).

    Fonctionne avec la page du site comme avec le HTML renvoyé par l'API (action=parse).
    On parcourt les titres de section (h2) et les blocs de texte (p, ul, ol)
    dans l'ordre de lecture, QUEL QUE SOIT leur niveau d'imbrication : selon la
    version du logiciel de Wikipedia, chaque section est rangée dans une balise
    <section> ou un titre dans un <div class="mw-heading">.
    """
    soup = BeautifulSoup(html, "html.parser")
    content = (soup.select_one("#mw-content-text .mw-parser-output") or soup.select_one("#mw-content-text")
               or soup.select_one(".mw-parser-output") or soup.body or soup)

    # On retire ce qui n'est pas du texte : notes [1], liens [edit], styles, scripts
    for junk in content.select("sup.reference, span.mw-editsection, style, script"):
        junk.decompose()

    sections = {"Introduction": []}
    current = "Introduction"
    links = []
    for tag in content.find_all(["h2", "p", "ul", "ol"]):
        if _a_ignorer(tag, content):
            continue
        if tag.name == "h2":
            current = tag.get_text(" ", strip=True)
            sections.setdefault(current, [])
            continue
        if section_kind(current) == "skip":
            continue
        text = re.sub(r"\s+([.,;:!?)])", r"\1", tag.get_text(" ", strip=True))  # "jeu ." -> "jeu."
        if text:
            sections[current].append(text)
        for a in tag.find_all("a", href=True):
            target = normalize_link(a["href"])
            if target:
                links.append(target)

    ignorees = [name for name in sections if section_kind(name) == "skip"]
    sections = {name: " ".join(parts) for name, parts in sections.items() if parts}
    description = " ".join(t for n, t in sections.items() if section_kind(n) == "description")
    reception = " ".join(t for n, t in sections.items() if section_kind(n) == "reception")

    return {
        "sections": list(sections),
        "sections_ignorees": ignorees,     # pour relire le tri des sections (notebook 02b)
        "text_description": description,
        "text_reception": reception,
        "links": sorted(set(links)),
        "infobox": lire_infobox(soup),
    }
