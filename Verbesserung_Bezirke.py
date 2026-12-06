"""
Projekt: Data Analysis, Aufgabe 1 Anwendung NLP Techniken auf unstruckturierte Texte

Datenquelle:
https://ordnungsamt.berlin.de/frontend.webservice.opendata/api/meldungen

Vorgehen:
1. Datensatz laden
2. Benötigte Bibliotheken installieren und importieren
3. Texte bereinigen und für NLP vorbereiten
4. Zwei Vektorisierungen: Bag-of-Words und TF-IDF
5. Zwei semantische Verfahren: LSA mit TruncatedSVD und LDA
6. Coherence Score zur Bewertung und Optimierung der Themenzahl
7. Ergebnisse und Grafiken für Entscheidungstragende aufbereiten
"""

# ============================================================
# SCHRITT 0: ABHÄNGIGKEITEN INSTALLIEREN
# ============================================================
# Fehlende Pakete werden automatisch über pip installiert.
#
# pip install requests pandas scikit-learn gensim nltk matplotlib spacy
# python -m spacy download de_core_news_sm
# python -m nltk.downloader stopwords

import subprocess
import sys
import importlib

pakete = {
    "requests": "requests",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "gensim": "gensim",
    "nltk": "nltk",
    "matplotlib": "matplotlib",
    "spacy": "spacy",
}

for modul, paket in pakete.items():
    try:
        importlib.import_module(modul)
    except ImportError:
        print(f"Installiere fehlendes Paket: {paket}")   #nachinstallieren, falls etwas fehlen sollte
        subprocess.check_call([sys.executable, "-m", "pip", "install", paket])

# ============================================================
# SCHRITT 1: BIBLIOTHEKEN UND RESSOURCEN LADEN
# ============================================================
import re
import math
import requests
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation

import nltk
from nltk.corpus import stopwords

import gensim                               #sooo wichtig
from gensim.models import CoherenceModel
from gensim import corpora

# NLTK-Stoppwörter, deutsch,  herunterladen, falls noch nicht vorhanden
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

# Deutsches spaCy-Modell laden.
# Falls es fehlt, wird es einmalig installiert.
try:
    import spacy

    try:
        nlp = spacy.load("de_core_news_sm", disable=["parser", "ner"])
    except OSError:
        print("Lade deutsches spaCy-Modell herunter ...")
        subprocess.check_call(
            [sys.executable, "-m", "spacy", "download", "de_core_news_sm"]
        )
        nlp = spacy.load("de_core_news_sm", disable=["parser", "ner"])

except ImportError:
    nlp = None
    print("spaCy ist nicht verfügbar. Es wird eine einfache Tokenisierung verwendet.")

# ============================================================
# SCHRITT 2: KONFIGURATION
# ============================================================
API_URL = "https://ordnungsamt.berlin.de/frontend.webservice.opendata/api/meldungen"

# Deutsche Stoppwörter und projektspezifische Störwörter bereinigen
stoppwoerter = set(stopwords.words("german"))
stoppwoerter.update({
    "meld", "meldung", "meldungen", "hallo", "sehr", "geehrte", "geehrter",
    "bitte", "danke", "seit", "sowie", "herr", "frau", "damen", "herren",
    "strasse", "straße", "berlin", "bezirk", "ordnung", "ordnungsamt",
})

# ============================================================
# SCHRITT 3: DATENSATZ LADEN
# ============================================================
def lade_datensatz(url=API_URL):
    """
    Lädt die Bürgerbeschwerden über die Open-Data-API.

    Rückgabe:
        pandas.DataFrame mit den Meldungen.
    """
    print("Lade Datensatz von der API ...")

    antwort = requests.get(url, timeout=120)
    antwort.raise_for_status()

    daten = antwort.json()

    # Die Meldungen stehen jetzt in dem Schlüssel "index" werden von da weiter bearbeitet
    meldungen = daten.get("index", [])

    if not meldungen:
        raise ValueError(                           #wenn der Datensatz nicht korrekt geladen wurde
            "Die API hat keine Meldungen unter 'index' geliefert. "
            f"Vorhandene Schlüssel: {list(daten.keys())}"
        )

    df = pd.DataFrame(meldungen)
    print(f"{len(df)} Meldungen erfolgreich geladen.")
    return df


# ============================================================
# SCHRITT 4: TEXTVORVERARBEITUNG
# ============================================================
def bereinige_text(text):
    """
    Bereinigt einen Beschwerdetext für die NLP-Analyse.

    Schritte:
    1. In Kleinbuchstaben umwandeln
    2. URLs, Zahlen und Sonderzeichen entfernen
    3. Tokenisierung
    4. Stoppwörter und sehr kurze Wörter entfernen
    5. Deutsche Lemmatisierung mit spaCy
    """
    if not isinstance(text, str):
        return ""

    # 1. Kleinschreibung
    text = text.lower()

    # 2. URLs, Zahlen und Sonderzeichen entfernen
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zäöüß\s]", " ", text)

    # 3. bis 5. Tokenisierung, Stoppwörter und Lemmatisierung in eine Schleife
    if nlp is not None:
        doc = nlp(text)

        token = [
            wort.lemma_.lower()
            for wort in doc
            if wort.is_alpha
            and not wort.is_stop
            and len(wort.lemma_) > 2
            and wort.lemma_.lower() not in stoppwoerter
        ]
    else:
        # Fallback ohne spaCy: einfache Tokenisierung ohne Lemmatisierung
        token = [
            wort
            for wort in text.split()
            if wort not in stoppwoerter and len(wort) > 2
        ]

    return " ".join(token)


# ============================================================
# SCHRITT 5: AUSGABE DER THEMEN
# ============================================================
def zeige_lda_themen(modell, vektorisierer, titel, n_woerter=10):
    """
    Gibt die wichtigsten Wörter je LDA-Thema aus.
    """
    begriffe = vektorisierer.get_feature_names_out()

    print(f"\n===== {titel} =====")
    for idx, thema in enumerate(modell.components_):
        top_woerter = [
            begriffe[i] for i in thema.argsort()[-n_woerter:][::-1]
        ]
        print(f"Thema {idx + 1}: {', '.join(top_woerter)}")


def zeige_lsa_themen(modell, vektorisierer, titel, n_woerter=10):
    """
    Gibt die wichtigsten Wörter je LSA-Thema aus.

    Bei LSA positive und negative Werte. Hier nur stärksten positiven
    Begriffe je Thema angezeigt.
    """
    begriffe = vektorisierer.get_feature_names_out()

    print(f"\n===== {titel} =====")
    for idx, komponente in enumerate(modell.components_):
        top_woerter = [
            begriffe[i] for i in komponente.argsort()[-n_woerter:][::-1]
        ]
        print(f"Thema {idx + 1}: {', '.join(top_woerter)}")


# ============================================================
# SCHRITT 6: COHERENCE SCORE BERECHNEN
# ============================================================
def berechne_coherence(
    themenzahl,
    count_matrix,
    count_vec,
    tokenisierte_texte,
    woerterbuch,
    n_woerter=10,
):
    """
    Trainiert ein sklearn-LDA mit der angegebenen Themenzahl und
    berechnet daraus den Coherence Score c_v mit gensim.
    """
    modell = LatentDirichletAllocation(
        n_components=themenzahl,
        random_state=42,
        learning_method="batch",
        max_iter=20,
    )
    modell.fit(count_matrix)

    begriffe = count_vec.get_feature_names_out()
    themen = []

    for komponente in modell.components_:
        top_indizes = komponente.argsort()[-n_woerter:][::-1]
        top_woerter = [begriffe[i] for i in top_indizes]

        # Nur Wörter behalten, die auch im gensim-Wörterbuch existieren
        top_woerter = [
            wort for wort in top_woerter
            if wort in woerterbuch.token2id
        ]

        # Ein Thema braucht mindestens zwei gültige Wörter
        if len(top_woerter) >= 2:
            themen.append(top_woerter)

    if not themen:
        raise ValueError(                   #Ausnahme, wenn nur ein Wort
            f"Für {themenzahl} Themen konnten keine gültigen Top-Wörter "
            "für den Coherence Score gebildet werden."
        )

    coherence_model = CoherenceModel(
        topics=themen,
        texts=tokenisierte_texte,
        dictionary=woerterbuch,
        coherence="c_v",
        processes=1,
    )

    return coherence_model.get_coherence(), modell


# ============================================================
# SCHRITT 7: GRAFISCHE DARSTELLUNG DER THEMEN
# ============================================================
def visualisiere_themen(
    modell,
    vektorisierer,
    titel,
    n_woerter=8,
    datei="themen_visualisierung.png",
):
    """
    Erstellt eine grafische Übersicht der wichtigsten Wörter je Thema.

    Für jedes Thema wird ein horizontales Balkendiagramm gezeichnet.
    """
    begriffe = vektorisierer.get_feature_names_out()
    anzahl_themen = len(modell.components_)

    spalten = 2
    zeilen = math.ceil(anzahl_themen / spalten)

    fig, axes = plt.subplots(
        zeilen,
        spalten,
        figsize=(14, 3.5 * zeilen),
    )

    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for thema_id, komponente in enumerate(modell.components_):
        top_indizes = komponente.argsort()[-n_woerter:][::-1]
        top_werte = komponente[top_indizes]
        top_begriffe = [begriffe[i] for i in top_indizes]

        ax = axes[thema_id]

        # Für barh von unten nach oben sortieren
        ax.barh(
            range(n_woerter),
            top_werte[::-1],
            color="steelblue",
        )

        ax.set_yticks(range(n_woerter))
        ax.set_yticklabels(top_begriffe[::-1])
        ax.set_title(f"Thema {thema_id + 1}")
        ax.set_xlabel("Gewichtung im Thema")
        ax.grid(axis="x", alpha=0.3)

    # Nicht benötigte Subplots ausblenden
    for leer in range(anzahl_themen, len(axes)):
        axes[leer].axis("off")

    fig.suptitle(titel, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(datei, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"Themenvisualisierung gespeichert unter: {datei}")


# ============================================================
# SCHRITT 8A: GRAFISCHE DARSTELLUNG DER VERTEILUNG
# ============================================================
def visualisiere_verteilung(
    verteilung,
    themen_top_woerter,
    datei="verteilung_beschwerden.png",
):
    """
    Erstellt ein Balkendiagramm zur Verteilung der Beschwerden
    """
    themen = list(verteilung.index)
    anzahl = list(verteilung.values)

    labels = []
    for thema in themen:
        woerter = ", ".join(themen_top_woerter.get(thema, [])[:3])
        labels.append(f"Thema {thema}\n{woerter}")

    gesamt = sum(anzahl)
    anteile = [wert / gesamt * 100 for wert in anzahl]

    fig, ax = plt.subplots(figsize=(12, 6))

    balken = ax.bar(
        range(len(themen)),
        anzahl,
        color="seagreen",
    )

    ax.set_xticks(range(len(themen)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Anzahl der Beschwerden")
    ax.set_xlabel("Thema und häufigste Begriffe")
    ax.set_title(
        "Verteilung der Beschwerden auf die extrahierten Themen",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)

    # Werte und Prozentanteile über den Balken anzeigen
    for balken_element, wert, anteil in zip(balken, anzahl, anteile):
        ax.text(
            balken_element.get_x() + balken_element.get_width() / 2,
            balken_element.get_height(),
            f"{wert}\n({anteil:.1f} %)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(datei, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"Verteilungsgrafik gespeichert unter: {datei}")

# ============================================================
# SCHRITT 8b: VISUALISIERUNG NACH BEZIRKEN
# ============================================================
def visualisiere_bezirke(df, datei="beschwerden_pro_bezirk.png"):
    """
    Zeigt die Anzahl der Beschwerden je Berliner Bezirk.
    """
    anzahl = df["bezirk"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    balken = ax.barh(
        anzahl.index,
        anzahl.values,
        color="teal",
    )

    ax.set_xlabel("Anzahl der Beschwerden")
    ax.set_ylabel("Bezirk")
    ax.set_title(
        "Anzahl der Beschwerden nach Berliner Bezirken",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3)

    # Werte am Ende der Balken anzeigen
    for balken_element, wert in zip(balken, anzahl.values):
        ax.text(
            balken_element.get_width(),
            balken_element.get_y() + balken_element.get_height() / 2,
            f" {wert}",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(datei, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"Bezirksgrafik gespeichert unter: {datei}")


def visualisiere_bezirk_thema_heatmap(
    df,
    themen_top_woerter,
    datei="bezirk_thema_heatmap.png",
):
    """
    Erstellt eine Heatmap: Bezirk x Thema. (was ist wo wichtig)
    """
    tabelle = pd.crosstab(df["bezirk"], df["dominantes_thema"])

    # Zeilenweise in Prozent umrechnen
    anteile = tabelle.div(tabelle.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(
        figsize=(max(10, len(tabelle.columns) * 1.4), 7)
    )

    bild = ax.imshow(
        anteile.values,
        cmap="YlGnBu",
        aspect="auto",
    )

    # Achsenbeschriftung
    ax.set_xticks(range(len(anteile.columns)))

    spalten_labels = []
    for thema in anteile.columns:
        woerter = ", ".join(themen_top_woerter.get(thema, [])[:2])
        spalten_labels.append(f"Thema {thema}\n{woerter}")

    ax.set_xticklabels(spalten_labels, rotation=0, fontsize=8)
    ax.set_yticks(range(len(anteile.index)))
    ax.set_yticklabels(anteile.index, fontsize=9)

    ax.set_xlabel("Thema")
    ax.set_ylabel("Bezirk")
    ax.set_title(
        "Anteil der Themen je Bezirk in Prozent",
        fontsize=14,
        fontweight="bold",
    )

    # Prozentwerte in die Zellen schreiben
    for i in range(anteile.shape[0]):
        for j in range(anteile.shape[1]):
            wert = anteile.iloc[i, j]
            farbe = "white" if wert > 20 else "black"
            ax.text(
                j,
                i,
                f"{wert:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color=farbe,
            )

    fig.colorbar(bild, ax=ax, label="Anteil in Prozent")
    fig.tight_layout()
    fig.savefig(datei, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"Bezirk-Thema-Heatmap gespeichert unter: {datei}")


def speichere_bezirk_thema_tabellen(
    df,
    themen_top_woerter,
):
    """
    Speichert die Bezirk-Thema-Auswertung als CSV.
    """
    tabelle = pd.crosstab(df["bezirk"], df["dominantes_thema"])

    # Absolute Zahlen speichern
    tabelle.to_csv(
        "bezirk_thema_absolute.csv",
        encoding="utf-8-sig",
    )

    # Prozentwerte je Bezirk speichern
    anteile = tabelle.div(tabelle.sum(axis=1), axis=0) * 100
    anteile.round(2).to_csv(
        "bezirk_thema_anteile.csv",
        encoding="utf-8-sig",
    )

    # Häufigstes Thema je Bezirk bestimmen
    top_thema = tabelle.idxmax(axis=1)
    top_anzahl = tabelle.max(axis=1)

    uebersicht = pd.DataFrame({
        "Bezirk": tabelle.index,
        "Haeufigstes_Thema": top_thema.values,
        "Top_Woerter": [
            ", ".join(themen_top_woerter.get(thema, [])[:3])
            for thema in top_thema.values
        ],
        "Anzahl_Meldungen": top_anzahl.values,
        "Anteil_im_Bezirk_Prozent": [
            round(tabelle.loc[bezirk, thema] / tabelle.loc[bezirk].sum() * 100, 2)
            for bezirk, thema in zip(tabelle.index, top_thema.values)
        ],
    })

    uebersicht.to_csv(
        "bezirk_top_thema.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== HÄUFIGSTES THEMA JE BEZIRK =====")
    print(uebersicht.to_string(index=False))

    print("\nGespeicherte Bezirkstabellen:")
    print("- bezirk_thema_absolute.csv")
    print("- bezirk_thema_anteile.csv")
    print("- bezirk_top_thema.csv")
# ============================================================
# SCHRITT 9: HAUPTPROGRAMM
# ============================================================
def main():
    # --------------------------------------------------------
    # 9.1 Datensatz laden
    # --------------------------------------------------------
    df = lade_datensatz()

    print("\nErste Zeilen des Datensatzes:")
    print(df.head())

    print("\nVerfügbare Spalten:")
    print(df.columns.tolist())

    if "betreff" not in df.columns:
        raise ValueError("Die erwartete Spalte 'betreff' fehlt im Datensatz.")

    if "sachverhalt" not in df.columns:
        raise ValueError("Die erwartete Spalte 'sachverhalt' fehlt im Datensatz.")

    # Betreff und Sachverhalt zu einem Gesamttext verbinden, analase dadurch besser
    # Der Betreff ist ein Pflichtfeld und daher immer vorhanden.
    df["text_roh"] = (
        df["betreff"].fillna("") + ". " + df["sachverhalt"].fillna("")
    ).str.strip()

    TEXT_SPALTE = "text_roh"

    # --------------------------------------------------------
    # 9.2 Texte bereinigen
    # --------------------------------------------------------
    print("\nBereinige Texte ...")
    df["text_bereinigt"] = df[TEXT_SPALTE].apply(bereinige_text)

    # Leere Texte entfernen
    df = df[df["text_bereinigt"].str.len() > 0].reset_index(drop=True)

    dokumente = df["text_bereinigt"].tolist()
    print(f"{len(dokumente)} bereinigte Dokumente stehen für die Analyse bereit.")

    if len(dokumente) < 20:
        raise ValueError(
            "Zu wenige Dokumente für eine sinnvolle Themenanalyse. "
            "Bitte API-Antwort und Textbereinigung prüfen."
        )

    # --------------------------------------------------------
    # 9.3 Vektorisierung A: Bag-of-Words
    # --------------------------------------------------------
    # CountVectorizer zählt, wie oft ein Wort in einem Dokument vorkommt.
    # Das passt gut zu LDA, weil LDA mit absoluten Wortzählungen arbeitet.
    count_vec = CountVectorizer(
        max_df=0.95,
        min_df=5,
        max_features=5000,
    )
    count_matrix = count_vec.fit_transform(dokumente)

    # --------------------------------------------------------
    # 9.4 Vektorisierung B: TF-IDF
    # --------------------------------------------------------
    # TF-IDF gewichtet Wörter danach, wie charakteristisch sie für ein
    # Dokument sind. Seltene, aussagekräftige Wörter erhalten mehr Gewicht.
    tfidf_vec = TfidfVectorizer(
        max_df=0.95,
        min_df=5,
        max_features=5000,
    )
    tfidf_matrix = tfidf_vec.fit_transform(dokumente)

    print("\n===== VERGLEICH DER VEKTORISIERUNGEN =====")
    print(
        f"Bag-of-Words: {count_matrix.shape[0]} Dokumente, "
        f"{count_matrix.shape[1]} Merkmale, "
        f"Gesamtwortzahl={count_matrix.sum():.0f}"
    )
    print(
        f"TF-IDF:       {tfidf_matrix.shape[0]} Dokumente, "
        f"{tfidf_matrix.shape[1]} Merkmale, "
        f"Gesamtgewicht={tfidf_matrix.sum():.2f}"
    )
    print(
        "Interpretation: Bag-of-Words zählt absolute Häufigkeiten. "
        "TF-IDF betont Wörter, die für einzelne Dokumente typisch sind."
    )

    # --------------------------------------------------------
    # 9.5 Semantische Analyse A: LSA mit TruncatedSVD
    # --------------------------------------------------------
    # LSA reduziert die TF-IDF-Matrix auf wenige latente Dimensionen.
    # Diese Dimensionen können als Themen interpretiert werden.
    ANZAHL_THEMEN_START = 10

    lsa = TruncatedSVD(
        n_components=ANZAHL_THEMEN_START,
        random_state=42,
    )
    lsa.fit(tfidf_matrix)

    zeige_lsa_themen(
        lsa,
        tfidf_vec,
        f"LSA-THEMEN MIT TRUNCATEDSVD ({ANZAHL_THEMEN_START} Themen)",
    )

    # --------------------------------------------------------
    # 9.6 Semantische Analyse B: LDA mit sklearn
    # --------------------------------------------------------
    # LDA modelliert Dokumente als Mischung aus Themen.
    # Jedes Thema wird als Verteilung über Wörter dargestellt.
    lda = LatentDirichletAllocation(
        n_components=ANZAHL_THEMEN_START,
        random_state=42,
        learning_method="batch",
        max_iter=20,
    )
    lda.fit(count_matrix)

    zeige_lda_themen(
        lda,
        count_vec,
        f"LDA-THEMEN ({ANZAHL_THEMEN_START} Themen)",
    )

    # --------------------------------------------------------
    # 9.7 Wörterbuch und Texte für den Coherence Score vorbereiten
    # --------------------------------------------------------
    tokenisierte_texte = [dokument.split() for dokument in dokumente]

    woerterbuch = corpora.Dictionary(tokenisierte_texte)

    # filtern anpassen, damit bei kurzen Texten genug Wörter bleiben
    woerterbuch.filter_extremes(no_below=2, no_above=0.9)

    print(f"\nWörterbuchgröße nach Filterung: {len(woerterbuch)} Begriffe")

    if len(woerterbuch) == 0:
        raise ValueError(
            "Das Wörterbuch ist leer. Bitte filter_extremes anpassen "
            "oder die Textbereinigung prüfen."
        )

    # Texte auf Wörter ausWörterbuch reduzieren
    tokenisierte_texte = [
        [wort for wort in text if wort in woerterbuch.token2id]
        for text in tokenisierte_texte
    ]

    # zu kleine Inhalte entfernen
    tokenisierte_texte = [
        text for text in tokenisierte_texte if len(text) >= 2
    ]

    if len(tokenisierte_texte) < 10:                #10 sollte eie gute Anzahl sein
        raise ValueError(
            "Zu wenige Dokumente mit verwertbaren Wörtern für LDA."
        )

    print(f"Dokumente für den Coherence Score: {len(tokenisierte_texte)}")

    # --------------------------------------------------------
    # 9.8 Coherence Score und optimale Themenzahl
    # --------------------------------------------------------
    themenbereiche = list(range(3, 13))             #bea index 0!!
    coherence_werte = []

    print("\n===== COHERENCE SCORE (c_v) =====")

    for k in themenbereiche:
        try:
            score, _ = berechne_coherence(
                k,
                count_matrix,
                count_vec,
                tokenisierte_texte,
                woerterbuch,
            )
        except Exception as fehler:
            print(f"Fehler bei {k} Themen: {fehler}")
            score = float("nan")

        coherence_werte.append(score)

        if not math.isnan(score):
            print(f"Coherence Score bei {k} Themen: {score:.4f}")
        else:
            print(f"Coherence Score bei {k} Themen: nicht berechenbar")

    # Nur gültige Werte für die Optimierung berücksichtigen, trifft bei vorhandenem DS nicht zu,
    # dient der Verallgemeinerung
    gueltige_werte = [
        (k, score)
        for k, score in zip(themenbereiche, coherence_werte)
        if not math.isnan(score)
    ]

    if not gueltige_werte:
        raise ValueError(
            "Für keine Themenzahl konnte ein Coherence Score berechnet werden."
        )

    bestes_k, bester_score = max(gueltige_werte, key=lambda paar: paar[1])

    print(
        f"\n>>> Optimale Themenzahl: {bestes_k} "
        f"(Coherence Score = {bester_score:.4f})"
    )

    # Coherence-Verlauf als Diagramm speichern
    plt.figure(figsize=(8, 5))
    plt.plot(themenbereiche, coherence_werte, marker="o")
    plt.axvline(
        bestes_k,
        color="red",
        linestyle="--",
        label=f"Optimum: {bestes_k} Themen",
    )
    plt.xlabel("Anzahl der Themen")
    plt.ylabel("Coherence Score (c_v)")
    plt.title("Coherence Score in Abhängigkeit von der Themenzahl")
    plt.legend()
    plt.tight_layout()
    plt.savefig("coherence_score.png", dpi=150)
    plt.show()

    # --------------------------------------------------------
    # 9.9 Finale Modelle mit optimaler Themenzahl
    # --------------------------------------------------------
    finale_lda = LatentDirichletAllocation(
        n_components=bestes_k,
        random_state=42,
        learning_method="batch",
        max_iter=20,
    )
    finale_lda.fit(count_matrix)

    zeige_lda_themen(
        finale_lda,
        count_vec,
        f"FINALE LDA-THEMEN ({bestes_k} Themen)",
    )

    finale_lsa = TruncatedSVD(
        n_components=bestes_k,
        random_state=42,
    )
    finale_lsa.fit(tfidf_matrix)

    zeige_lsa_themen(
        finale_lsa,
        tfidf_vec,
        f"FINALE LSA-THEMEN ({bestes_k} Themen)",
    )

    # Grafische Darstellung der finalen LDA-Themen
    visualisiere_themen(
        finale_lda,
        count_vec,
        f"Top-Begriffe der {bestes_k} LDA-Themen",
        n_woerter=8,
        datei="themen_visualisierung.png",
    )

    # --------------------------------------------------------
    # 9.10 Themen den Dokumenten zuordnen
    # --------------------------------------------------------
    # Für jedes Dokument wird das Thema mit der höchsten
    # Wahrscheinlichkeit im finalen LDA-Modell gewählt.
    dokument_themen = finale_lda.transform(count_matrix).argmax(axis=1)
    df["dominantes_thema"] = dokument_themen + 1

    verteilung = df["dominantes_thema"].value_counts().sort_index()

    print("\n===== VERTEILUNG DER BESCHWERDEN AUF DIE THEMEN =====")

    begriffe = count_vec.get_feature_names_out()
    themen_uebersicht = []

    for thema_id, anzahl in verteilung.items():
        top_woerter = [
            begriffe[i]
            for i in finale_lda.components_[thema_id - 1]
            .argsort()[-7:][::-1]
        ]

        print(
            f"Thema {thema_id} "
            f"({', '.join(top_woerter)}): "
            f"{anzahl} Meldungen"
        )

        themen_uebersicht.append({
            "Thema": thema_id,
            "Top_Woerter": ", ".join(top_woerter),
            "Anzahl_Meldungen": anzahl,
        })

    # Top-Wörter für Beschriftung
    themen_top_woerter = {
        eintrag["Thema"]: eintrag["Top_Woerter"].split(", ")
        for eintrag in themen_uebersicht
    }

    # Grafische Darstellung der Beschwerdeverteilung
    visualisiere_verteilung(
        verteilung,
        themen_top_woerter,
        datei="verteilung_beschwerden.png",
    )
    # Beschwerden pro Bezirk
    visualisiere_bezirke(
        df,
        datei="beschwerden_pro_bezirk.png",
    )

    # Heatmap: Welche Themen treten in welchem Bezirk auf?
    visualisiere_bezirk_thema_heatmap(
        df,
        themen_top_woerter,
        datei="bezirk_thema_heatmap.png",
    )

    # Tabellen mit absoluten Zahlen und Anteilen speichern
    speichere_bezirk_thema_tabellen(
        df,
        themen_top_woerter,
    )
    # --------------------------------------------------------
    # 9.11 Ergebnisse speichern
    # --------------------------------------------------------
    df[
        [TEXT_SPALTE, "text_bereinigt", "dominantes_thema"]
    ].to_csv(
        "beschwerden_mit_themen.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(themen_uebersicht).to_csv(
        "themen_uebersicht.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nGespeicherte Dateien:")
    print("- beschwerden_mit_themen.csv")
    print("- themen_uebersicht.csv")
    print("- coherence_score.png")
    print("- themen_visualisierung.png")
    print("- verteilung_beschwerden.png")


# ============================================================
# EINSTIEGSPUNKT
# ============================================================
# Der Guard und freeze_support() sind unter Windows wichtig,
# damit keine Multiprocessing-Fehler auftreten, Fehlersuche hier ist sonst sehr aufwendig
from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    main()