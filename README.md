# CarValue AI

KI-gestützte Kaufentscheidung für Gebrauchtwagen auf Basis von Machine Learning.

## Projektidee

Der Gebrauchtwagenmarkt ist für Käufer oft unübersichtlich. Viele Fahrzeuge werden über oder unter ihrem realistischen Markt-Angebotspreis angeboten. CarValue AI soll Nutzer dabei unterstützen, einen fairen Angebotspreis einzuschätzen und eine datenbasierte Kaufentscheidung zu treffen.

## Ziel der Anwendung

Die Anwendung prognostiziert den erwarteten Angebotspreis eines Gebrauchtwagens anhand technischer und marktbezogener Fahrzeugmerkmale. Zusätzlich wird aus der Differenz zwischen Modellprognose und eingegebenem Angebotspreis eine Empfehlung abgeleitet.

## Geplante Funktionen

- Preisprognose für Gebrauchtwagen
- Vergleich zwischen Angebotspreis und geschätztem Markt-Angebotspreis
- automatische Bewertung: gutes Angebot, fairer Preis oder überteuert
- Kaufempfehlung: Kaufen, Verhandeln oder Nicht empfehlenswert
- explorative Datenanalyse mit Visualisierungen
- Modellvergleich mehrerer Regressionsmodelle
- Feature Importance / Explainable AI
- interaktive Streamlit-App

## Machine-Learning-Ansatz

Hauptaufgabe:

- Regression zur Vorhersage des Fahrzeugpreises

Zusätzliche Bewertung:

- regelbasierte Klassifikation der Preisabweichung

Geplante Modelle:

- Lineare Regression
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Geplante Metriken:

- MAE
- RMSE
- R²

## QUA³CK-Prozess

Das Projekt wird nach dem QUA³CK-Prozessmodell strukturiert:

| Phase | Inhalt |
|---|---|
| Q - Question | Problemstellung, Zielgruppe, KPIs |
| U - Understanding the Data | Datenanalyse, Datenqualität, Visualisierungen |
| A³ - Algorithms | Modellauswahl, Feature Engineering, Hyperparameter |
| C - Conclude and Compare | Modellvergleich und Bewertung |
| K - Knowledge Transfer | Streamlit-App, GitHub-Dokumentation, Ergebnispräsentation |

## Projektstruktur

`	ext
CarValue-AI/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── documents/
├── models/
├── notebooks/
├── src/
├── app.py
├── requirements.txt
├── README.md
├── GLOSSARY.md
├── AI_TOOL_DISCLOSURE.md
└── .gitignore
