# ============================================================
# SCHRITT 0: ABHÄNGIGKEITEN INSTALLIEREN
# ============================================================

import subprocess
import sys
import importlib

pakete = {
    "requests": "requests",
    "pandas": "pandas",
    "numpy": "numpy",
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
        print(f"Installiere fehlendes Paket: {paket}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", paket])

# ============================================================
# SCHRITT 1: BIBLIOTHEKEN UND RESSOURCEN LADEN
# ============================================================
import re
import math
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation, NMF

import nltk
from nltk.corpus import stopwords

import gensim
from gensim.models import CoherenceModel, EnsembleLda
from gensim import corpora

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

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

stoppwoerter = set(stopwords.words("german"))
stoppwoerter.update({
    "meld", "meldung", "meldungen", "hallo", "sehr", "geehrte", "geehrter",
    "bitte", "danke", "seit", "sowie", "herr", "frau", "damen", "herren",
    "strasse", "straße", "berlin", "bezirk", "ordnung", "ordnungsamt", "NaN"
})


# ============================================================
# SCHRITT 3: DATENSATZ LADEN
# ============================================================
def lade_datensatz(url=API_URL):
    print("Lade Datensatz von der API ...")

    antwort = requests.get(url, timeout=120)
    antwort.raise_for_status()

    daten = antwort.json()
    meldungen = daten.get("index", [])

    if not meldungen:
        raise ValueError(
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
    Bereinigt einen Beschwerdetext für die NLP-Analyse:
    Kleinschreibung, URLs/Zahlen/Sonderzeichen entfernen,
    Tokenisierung, Stoppwörter entfernen, Lemmatisierung (spaCy).
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zäöüß\s]", " ", text)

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
    """Gibt die wichtigsten Wörter je LDA-Thema aus."""
    begriffe = vektorisierer.get_feature_names_out()

    print(f"\n===== {titel} =====")
    for idx, thema in enumerate(modell.components_):
        top_woerter = [
            begriffe[i] for i in thema.argsort()[-n_woerter:][::-1]
        ]
        print(f"Thema {idx + 1}: {', '.join(top_woerter)}")


def zeige_lsa_themen(modell, vektorisierer, titel, n_woerter=10):
    """Gibt die wichtigsten Wörter je LSA-/NMF-Thema aus."""
    begriffe = vektorisierer.get_feature_names_out()

    print(f"\n===== {titel} =====")
    for idx, komponente in enumerate(modell.components_):
        top_woerter = [
            begriffe[i] for i in komponente.argsort()[-n_woerter:][::-1]
        ]
        print(f"Thema {idx + 1}: {', '.join(top_woerter)}")


# ============================================================
# SCHRITT 6: COHERENCE SCORE (LDA, NMF, eLDA)
# ============================================================
def berechne_coherence(
    themenzahl,
    count_matrix,
    count_vec,
    tokenisierte_texte,
    woerterbuch,
    n_woerter=10,
):
    """Trainiert sklearn-LDA und berechnet c_v mit gensim."""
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

        top_woerter = [
            wort for wort in top_woerter
            if wort in woerterbuch.token2id
        ]

        if len(top_woerter) >= 2:
            themen.append(top_woerter)

    if not themen:
        raise ValueError(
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


def themen_aus_komponenten(modell, vektorisierer, woerterbuch, n_woerter=10):
    """Top-Wörter je Thema (für NMF), nur Wörter aus dem gensim-Wörterbuch."""
    begriffe = vektorisierer.get_feature_names_out()
    themen = []
    for komponente in modell.components_:
        top = [begriffe[i] for i in komponente.argsort()[-n_woerter:][::-1]]
        top = [w for w in top if w in woerterbuch.token2id]
        if len(top) >= 2:
            themen.append(top)
    return themen


def coherence_von_themen(themen, tokenisierte_texte, woerterbuch):
    """c_v-Coherence für fertige Themenlisten (NMF, eLDA)."""
    if not themen:
        return float("nan")
    return CoherenceModel(
        topics=themen,
        texts=tokenisierte_texte,
        dictionary=woerterbuch,
        coherence="c_v",
        processes=1,
    ).get_coherence()


def berechne_coherence_nmf(
    themenzahl,
    tfidf_matrix,
    tfidf_vec,
    tokenisierte_texte,
    woerterbuch,
    n_woerter=10,
):
    """Trainiert NMF auf der TF-IDF-Matrix und berechnet c_v."""
    modell = NMF(
        n_components=themenzahl,
        init="nndsvd",
        random_state=42,
        max_iter=400,
    )
    modell.fit(tfidf_matrix)
    themen = themen_aus_komponenten(modell, tfidf_vec, woerterbuch, n_woerter)
    score = coherence_von_themen(themen, tokenisierte_texte, woerterbuch)
    return score, modell


def trainiere_elda(korpus, woerterbuch, themenzahl, n_modelle=5, n_woerter=10):
    """
    Ensemble-LDA: trainiert mehrere LDA-Modelle und behält nur Themen,
    die über die Modelle hinweg stabil auftreten.
    """
    elda = EnsembleLda(
        corpus=korpus,
        id2word=woerterbuch,
        num_topics=themenzahl,
        num_models=n_modelle,
        passes=5,
        iterations=100,
        random_state=42,
    )
    matrix = elda.get_topics()   # Form: (stabile Themen, Vokabular)
    themen = [
        [woerterbuch[i] for i in zeile.argsort()[-n_woerter:][::-1]]
        for zeile in matrix
    ]
    return elda, themen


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
    """Horizontale Balkendiagramme der wichtigsten Wörter je Thema."""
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

    for leer in range(anzahl_themen, len(axes)):
        axes[leer].axis("off")

    fig.suptitle(titel, fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(datei, dpi=150, bbox_inches="tight")
    plt.show()

    print(f"Themenvisualisierung gespeichert unter: {datei}")


# ============================================================
# SCHRITT 8A: VERTEILUNG DER BESCHWERDEN
# ============================================================
def visualisiere_verteilung(
    verteilung,
    themen_top_woerter,
    datei="verteilung_beschwerden.png",
):
    """Balkendiagramm zur Verteilung der Beschwerden."""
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
# SCHRITT 8B: VISUALISIERUNG NACH BEZIRKEN
# ============================================================
def visualisiere_bezirke(df, datei="beschwerden_pro_bezirk.png"):
    """Anzahl der Beschwerden je Berliner Bezirk."""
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
    """Heatmap Bezirk x Thema (Anteile in Prozent)."""
    tabelle = pd.crosstab(df["bezirk"], df["dominantes_thema"])
    anteile = tabelle.div(tabelle.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(
        figsize=(max(10, len(tabelle.columns) * 1.4), 7)
    )

    bild = ax.imshow(
        anteile.values,
        cmap="YlGnBu",
        aspect="auto",
    )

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
    """Speichert die Bezirk-Thema-Auswertung als CSV."""
    tabelle = pd.crosstab(df["bezirk"], df["dominantes_thema"])

    tabelle.to_csv(
        "bezirk_thema_absolute.csv",
        encoding="utf-8-sig",
    )

    anteile = tabelle.div(tabelle.sum(axis=1), axis=0) * 100
    anteile.round(2).to_csv(
        "bezirk_thema_anteile.csv",
        encoding="utf-8-sig",
    )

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
# SCHRITT 8C: TOP-THEMEN
# ============================================================
def top_themen(df, spalte, modell, vektorisierer, n=3, n_woerter=7):
    """Gibt die n größten Themen mit Top-Wörtern und Anteil zurück."""
    begriffe = vektorisierer.get_feature_names_out()
    zaehlung = df[spalte].value_counts().head(n)
    gesamt = len(df)

    zeilen = []
    for rang, (thema_id, anzahl) in enumerate(zaehlung.items(), start=1):
        woerter = [
            begriffe[i]
            for i in modell.components_[thema_id - 1].argsort()[-n_woerter:][::-1]
        ]
        zeilen.append({
            "Rang": rang,
            "Thema": thema_id,
            "Top_Woerter": ", ".join(woerter),
            "Anzahl_Meldungen": anzahl,
            "Anteil_Prozent": round(anzahl / gesamt * 100, 2),
        })
    return pd.DataFrame(zeilen)

# ============================================================
# SCHRITT 8D: ÜBERSICHT DER VARIABLEN
# ============================================================
def zeige_variablen(variablen, titel, max_laenge=120):
    """
    Gibt Name, Typ und Endwert der übergebenen Variablen aus.
    Große Objekte werden gekürzt, Module und Funktionen übersprungen.
    """
    import types

    print(f"\n===== {titel} =====")

    for name in sorted(variablen):
        wert = variablen[name]

        if name.startswith("__"):
            continue
        if isinstance(wert, (types.ModuleType, types.FunctionType, type)):
            continue

        typ = type(wert).__name__

        if hasattr(wert, "shape"):
            text = f"Form {wert.shape}"
        elif isinstance(wert, (list, tuple, set, dict)):
            text = f"{len(wert)} Elemente"
            if len(wert) > 0:
                text += f", Anfang: {str(list(wert)[:3])}"
        else:
            text = repr(wert)

        if len(text) > max_laenge:
            text = text[:max_laenge] + " ..."

        print(f"{name} ({typ}) = {text}")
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

    df["text_roh"] = (
        df["betreff"].fillna("") + ". " + df["sachverhalt"].fillna("")
    ).str.strip()

    TEXT_SPALTE = "text_roh"

    # --------------------------------------------------------
    # 9.2 Texte bereinigen
    # --------------------------------------------------------
    print("\nBereinige Texte ...")
    df["text_bereinigt"] = df[TEXT_SPALTE].apply(bereinige_text)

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
    count_vec = CountVectorizer(
        max_df=0.95,
        min_df=5,
        max_features=5000,
    )
    count_matrix = count_vec.fit_transform(dokumente)

    # --------------------------------------------------------
    # 9.4 Vektorisierung B: TF-IDF
    # --------------------------------------------------------
    tfidf_vec = TfidfVectorizer(
        max_df=0.95,
        min_df=5,
        max_features=5000,
    )
    tfidf_matrix = tfidf_vec.fit_transform(dokumente)

    # Dokumente ohne verbleibende Wörter entfernen (sonst argmax -> Thema 1)
    behalten = np.asarray(count_matrix.sum(axis=1)).ravel() > 0
    count_matrix = count_matrix[behalten]
    tfidf_matrix = tfidf_matrix[behalten]
    df = df[behalten].reset_index(drop=True)
    dokumente = [d for d, b in zip(dokumente, behalten) if b]
    print(f"{len(dokumente)} Dokumente nach Filterung leerer Zeilen.")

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
    # 9.5 LSA mit TruncatedSVD
    # --------------------------------------------------------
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
    # 9.6 LDA mit sklearn
    # --------------------------------------------------------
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
    # 9.7 Wörterbuch und Texte für den Coherence Score
    # --------------------------------------------------------
    tokenisierte_texte = [dokument.split() for dokument in dokumente]

    woerterbuch = corpora.Dictionary(tokenisierte_texte)
    woerterbuch.filter_extremes(no_below=2, no_above=0.9)

    print(f"\nWörterbuchgröße nach Filterung: {len(woerterbuch)} Begriffe")

    if len(woerterbuch) == 0:
        raise ValueError(
            "Das Wörterbuch ist leer. Bitte filter_extremes anpassen "
            "oder die Textbereinigung prüfen."
        )

    tokenisierte_texte = [
        [wort for wort in text if wort in woerterbuch.token2id]
        for text in tokenisierte_texte
    ]

    tokenisierte_texte = [
        text for text in tokenisierte_texte if len(text) >= 2
    ]

    if len(tokenisierte_texte) < 10:
        raise ValueError(
            "Zu wenige Dokumente mit verwertbaren Wörtern für LDA."
        )

    print(f"Dokumente für den Coherence Score: {len(tokenisierte_texte)}")

    # --------------------------------------------------------
    # 9.8 Coherence Score und optimale Themenzahl (LDA und NMF)
    # --------------------------------------------------------
    themenbereiche = list(range(3, 13))
    coherence_werte = []

    print("\n===== COHERENCE SCORE (c_v) LDA =====")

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
        f"\n>>> LDA optimal: {bestes_k} Themen "
        f"(Coherence Score = {bester_score:.4f})"
    )

    coherence_nmf = []
    print("\n===== COHERENCE SCORE (c_v) NMF =====")
    for k in themenbereiche:
        try:
            score_nmf, _ = berechne_coherence_nmf(
                k,
                tfidf_matrix,
                tfidf_vec,
                tokenisierte_texte,
                woerterbuch,
            )
        except Exception as fehler:
            print(f"NMF-Fehler bei {k} Themen: {fehler}")
            score_nmf = float("nan")
        coherence_nmf.append(score_nmf)
        print(f"NMF Coherence bei {k} Themen: {score_nmf:.4f}")

    gueltige_nmf = [
        (k, s) for k, s in zip(themenbereiche, coherence_nmf)
        if not math.isnan(s)
    ]
    if not gueltige_nmf:
        raise ValueError("Für NMF konnte kein Coherence Score berechnet werden.")
    bestes_k_nmf, bester_score_nmf = max(gueltige_nmf, key=lambda p: p[1])
    print(
        f">>> NMF optimal: {bestes_k_nmf} Themen "
        f"(Coherence Score = {bester_score_nmf:.4f})"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(themenbereiche, coherence_werte, marker="o", label="LDA (Counts)")
    plt.plot(themenbereiche, coherence_nmf, marker="s", label="NMF (TF-IDF)")
    plt.axvline(
        bestes_k, color="blue", linestyle="--", alpha=0.5,
        label=f"LDA-Optimum: {bestes_k}",
    )
    plt.axvline(
        bestes_k_nmf, color="orange", linestyle="--", alpha=0.5,
        label=f"NMF-Optimum: {bestes_k_nmf}",
    )
    plt.xlabel("Anzahl der Themen")
    plt.ylabel("Coherence Score (c_v)")
    plt.title("Coherence Score: LDA vs. NMF")
    plt.legend()
    plt.tight_layout()
    plt.savefig("coherence_score.png", dpi=150)
    plt.show()

    # --------------------------------------------------------
    # 9.9 Finale Modelle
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

    finale_nmf = NMF(
        n_components=bestes_k_nmf,
        init="nndsvd",
        random_state=42,
        max_iter=400,
    )
    finale_nmf.fit(tfidf_matrix)

    zeige_lsa_themen(
        finale_nmf,
        tfidf_vec,
        f"FINALE NMF-THEMEN ({bestes_k_nmf} Themen)",
    )

    visualisiere_themen(
        finale_nmf,
        tfidf_vec,
        f"Top-Begriffe der {bestes_k_nmf} NMF-Themen",
        n_woerter=8,
        datei="themen_visualisierung_nmf.png",
    )

    # eLDA: stabile Themen über mehrere LDA-Läufe
    korpus = [woerterbuch.doc2bow(text) for text in tokenisierte_texte]
    elda, elda_themen = trainiere_elda(korpus, woerterbuch, bestes_k)

    print(f"\n===== eLDA: {len(elda_themen)} von {bestes_k} Themen stabil =====")
    for idx, thema in enumerate(elda_themen, 1):
        print(f"Thema {idx}: {', '.join(thema)}")

    elda_score = coherence_von_themen(
        elda_themen, tokenisierte_texte, woerterbuch
    )
    print(f"eLDA Coherence Score (c_v): {elda_score:.4f}")
    print(
        f"Vergleich c_v: LDA={bester_score:.4f} | "
        f"NMF={bester_score_nmf:.4f} | eLDA={elda_score:.4f}"
    )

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
    dokument_themen = finale_lda.transform(count_matrix).argmax(axis=1)
    df["dominantes_thema"] = dokument_themen + 1
    df["nmf_thema"] = finale_nmf.transform(tfidf_matrix).argmax(axis=1) + 1

    print("\nNMF-Verteilung:")
    print(df["nmf_thema"].value_counts().sort_index())

    top3_lda = top_themen(df, "dominantes_thema", finale_lda, count_vec)
    top3_nmf = top_themen(df, "nmf_thema", finale_nmf, tfidf_vec)

    print("\n===== TOP 3 THEMEN (LDA) =====")
    print(top3_lda.to_string(index=False))
    print("\n===== TOP 3 THEMEN (NMF) =====")
    print(top3_nmf.to_string(index=False))

    top3_lda.to_csv("top3_themen_lda.csv", index=False, encoding="utf-8-sig")
    top3_nmf.to_csv("top3_themen_nmf.csv", index=False, encoding="utf-8-sig")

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

    themen_top_woerter = {
        eintrag["Thema"]: eintrag["Top_Woerter"].split(", ")
        for eintrag in themen_uebersicht
    }

    visualisiere_verteilung(
        verteilung,
        themen_top_woerter,
        datei="verteilung_beschwerden.png",
    )

    visualisiere_bezirke(
        df,
        datei="beschwerden_pro_bezirk.png",
    )

    visualisiere_bezirk_thema_heatmap(
        df,
        themen_top_woerter,
        datei="bezirk_thema_heatmap.png",
    )

    speichere_bezirk_thema_tabellen(
        df,
        themen_top_woerter,
    )

    # --------------------------------------------------------
    # 9.11 Ergebnisse speichern
    # --------------------------------------------------------
    df[
        [TEXT_SPALTE, "text_bereinigt", "dominantes_thema", "nmf_thema"]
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
    print("- top3_themen_lda.csv")
    print("- top3_themen_nmf.csv")
    print("- coherence_score.png")
    print("- themen_visualisierung.png")
    print("- themen_visualisierung_nmf.png")
    print("- verteilung_beschwerden.png")
    print("- beschwerden_pro_bezirk.png")
    print("- bezirk_thema_heatmap.png")
    print("- bezirk_thema_absolute.csv, bezirk_thema_anteile.csv, bezirk_top_thema.csv")
    zeige_variablen(dict(locals()), "VARIABLEN IN main() UND IHRE ENDWERTE")
    zeige_variablen(dict(globals()), "GLOBALE VARIABLEN UND IHRE ENDWERTE")

# ============================================================
# EINSTIEGSPUNKT
# ============================================================
# Der Guard und freeze_support() sind unter Windows wichtig,
# damit keine Multiprocessing-Fehler auftreten.
from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    main()