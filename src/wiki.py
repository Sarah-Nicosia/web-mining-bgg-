"""
Collecte web : Wikidata (API SPARQL) et Wikipedia (scraping HTML).

Outils du cours : `requests` pour télécharger, `BeautifulSoup` pour parser.
"""

import re
import time
from pathlib import Path
from urllib.parse import quote, unquote

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Wikimedia demande un User-Agent qui identifie le projet et donne un contact.
HEADERS = {"User-Agent": "MLSMM2153-WebMining-student-project/1.0 (contact: sarah.nicosia@student.uclouvain.be)"}

SPARQL_URL = "https://query.wikidata.org/sparql"
WIKI_BASE = "https://en.wikipedia.org/wiki/"
PAUSE = 0.5  # secondes entre deux pages : on reste poli avec le serveur

# Sections qui décrivent le SUCCÈS du jeu (prix, ventes, critiques) :
# elles risquent de contenir la réponse (fuite). On les garde à part.
RECEPTION_KEYWORDS = ["reception", "award", "accolade", "review", "sales", "legacy", "honors", "honours"]

# Sections sans intérêt pour décrire le jeu
SKIPPED_SECTIONS = ["see also", "references", "notes", "external links", "further reading", "bibliography", "sources"]


# --------------------------------------------------------------------------
# 1. Wikidata : relier l'ID BoardGameGeek à l'article Wikipedia
# --------------------------------------------------------------------------
def run_sparql(query):
    """Envoie une requête SPARQL à Wikidata et renvoie un DataFrame."""
    response = requests.get(SPARQL_URL, params={"query": query, "format": "json"}, headers=HEADERS, timeout=120)
    response.raise_for_status()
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

# P287 = « designed by » (auteur du jeu), P178 = « developer », P123 = « publisher »
QUERY_PEOPLE = """
SELECT ?bgg_id ?role ?person ?personLabel WHERE {
  ?item wdt:P2339 ?bgg_id .
  { ?item wdt:P287|wdt:P178 ?person . BIND("designer" AS ?role) }
  UNION
  { ?item wdt:P123 ?person . BIND("publisher" AS ?role) }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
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


# --------------------------------------------------------------------------
# 2. Wikipedia : télécharger et parser une page
# --------------------------------------------------------------------------
def download_page(title, cache_dir):
    """Télécharge la page HTML d'un article, avec un cache sur disque.

    Si la page est déjà dans le cache, on ne la retélécharge pas : on peut
    relancer le notebook sans refaire 3 000 requêtes.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (quote(title, safe="") + ".html")
    if path.exists():
        return path.read_text(encoding="utf-8")

    response = requests.get(WIKI_BASE + quote(title), headers=HEADERS, timeout=30)
    response.raise_for_status()
    path.write_text(response.text, encoding="utf-8")
    time.sleep(PAUSE)
    return response.text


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
    lower = name.lower()
    if any(word in lower for word in SKIPPED_SECTIONS):
        return "skip"
    if any(word in lower for word in RECEPTION_KEYWORDS):
        return "reception"
    return "description"


def parse_infobox(soup):
    """Lit les lignes « Designers » et « Publishers » de l'encadré (infobox)."""
    people = {"designer": [], "publisher": []}
    box = soup.select_one("table.infobox")
    if box is None:
        return people
    for row in box.find_all("tr"):
        header, cell = row.find("th"), row.find("td")
        if header is None or cell is None:
            continue
        label = header.get_text(" ", strip=True).lower()
        role = "designer" if label.startswith("designer") else "publisher" if label.startswith("publisher") else None
        if role is None:
            continue
        # Les noms sont séparés par des retours à la ligne (<br>) ou dans des listes
        for br in cell.find_all("br"):
            br.replace_with("\n")
        names = [n.strip(" ,;") for n in cell.get_text("\n").split("\n")]
        people[role] += [n for n in names if n and not n.startswith("[")]
    return people


def parse_article(html):
    """Extrait d'une page Wikipedia : le texte par section, les liens internes,
    et les auteurs/éditeurs de l'infobox.

    On parcourt les titres de section (h2) et les blocs de texte (p, ul, ol)
    dans l'ordre de lecture, QUEL QUE SOIT leur niveau d'imbrication. C'est
    important : depuis 2025, Wikipedia range chaque section dans une balise
    <section>, et les paragraphes ne sont plus directement sous le contenu.
    """
    soup = BeautifulSoup(html, "html.parser")
    content = (soup.select_one("#mw-content-text .mw-parser-output")
               or soup.select_one("#mw-content-text") or soup.body or soup)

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

    sections = {name: " ".join(parts) for name, parts in sections.items() if parts}
    description = " ".join(t for n, t in sections.items() if section_kind(n) == "description")
    reception = " ".join(t for n, t in sections.items() if section_kind(n) == "reception")

    return {
        "sections": list(sections),
        "text_description": description,
        "text_reception": reception,
        "links": sorted(set(links)),
        "infobox": parse_infobox(soup),
    }
