# DeepLearning_AgeClassification

Vorhersage von **Alter** (Regression) und **Geschlecht** (binäre Klassifikation) aus 3D-T1-MRT-Aufnahmen des Gehirns mit einem 3D-CNN in PyTorch und MONAI. Projekt im Modul Deep Learning (BSc Business AI, FHNW, HS 2026); Abgabe als Colab-Notebook mit Experimentierjournal.

**Team:** Vanessa, Melissa und Elisa

## Abgabe

**Abgabe-Notebook:** [`notebooks/BrainAge_Handin.ipynb`](notebooks/BrainAge_Handin.ipynb) [![In Colab öffnen](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/titepasile/DeepLearning_AgeClassification/blob/main/notebooks/BrainAge_Handin.ipynb)

Das Notebook enthält den ganzen Code, alle Outputs und Plots und unser Experimentierjournal zu allen 11 Punkten des Bewertungsrasters. Es kann direkt auf GitHub oder in Colab gelesen werden, ohne etwas auszuführen. Alle Modelle sind trainiert, und das Testset wurde einmal ausgewertet. Die wichtigsten Ergebnisse stehen unten unter [Ergebnisse](#ergebnisse).

Die Notebooks `01`–`04` sind unsere Vorarbeit (Datenanalyse, Vorverarbeitung, Augmentation/Metriken/Loss und das erste Trainings-Notebook). Ihr Inhalt ist im Abgabe-Notebook zusammengefasst.

---

## Inhalt

1. [Einführung und Zielsetzung](#einführung-und-zielsetzung)
2. [Datensatz](#datensatz)
3. [Pipeline im Überblick](#pipeline-im-überblick)
4. [Methodik](#methodik)
5. [Projektstruktur](#projektstruktur)
6. [Setup und Ausführung](#setup-und-ausführung)
7. [Bezug zum Bewertungsraster](#bezug-zum-bewertungsraster)
8. [Ergebnisse](#ergebnisse)
9. [Quellen](#quellen)

---

## Einführung und Zielsetzung

Wir analysieren 3D-Magnetresonanztomographie-Daten (MRT) des menschlichen Gehirns. Die Aufnahmen liegen als dreidimensionale Volumen im Format **NIfTI** (*Neuroimaging Informatics Technology Initiative*, `.nii.gz`) vor. Grundlage ist das öffentliche **IXI Dataset** (brain-development.org), daraus die **T1-gewichteten** Aufnahmen.

PyTorch ist primär auf 2D-Bilder ausgelegt. Für Laden, Reorientieren, Resampling und Augmentation der 3D-Volumen nutzen wir deshalb **MONAI** (*Medical Open Network for AI*) zusammen mit PyTorch.

**Ziel:** Ein CNN mit gemeinsamem Backbone und zwei Ausgängen soll aus einem einzelnen T1-Scan

- das **Alter in Jahren** schätzen (Regression, Hauptaufgabe), und
- das **Geschlecht** bestimmen (binäre Klassifikation).

Der Anspruch ist nicht nur ein guter Gesamtwert, sondern ein Modell, das über **alle Altersgruppen, beide Geschlechter und alle drei Spitäler** vergleichbar gut funktioniert und das Gehirn liest statt den Scanner.

## Datensatz

| | |
|---|---|
| Quelle | IXI Dataset, T1-gewichtete Aufnahmen ([Daten im Team-Drive](https://drive.google.com/drive/folders/1puGPP0X4B0zAWCUHPMoq6WB5ZMjP9Ss_?usp=drive_link)) |
| Scans | 581 T1-Volumen, sagittal aufgenommen, 256 × 256 × 130–150 Voxel, 0.94 × 0.94 × 1.2 mm |
| Spitäler / Scanner | Guy's Hospital (Philips 1.5 T, 322 Scans), Hammersmith Hospital «HH» (Philips 3 T, 185), Institute of Psychiatry «IOP» (GE 1.5 T, 74) |
| Labels | `data/dataset/IXI.xls`: 619 Zeilen mit Alter, Geschlecht und weiteren Demografiedaten |
| Nutzbar | **561 Personen** mit Scan und gültigem Label |

Vom Rohdatensatz zu den nutzbaren Personen:

| Schritt | Anzahl |
|---|---|
| Zeilen in der rohen Labeltabelle | 619 |
| − Zeilen ohne Alter (kein Scandatum oder kein Geburtsdatum) | −29 |
| − doppelte Zeilen zusammengeführt (stimmen in Alter und Geschlecht überein) | −23 |
| − widersprüchliche Duplikate (IXI219: Alter 53 vs. 58; IXI328: Alter und Geschlecht) | −4 |
| **Personen in `dataset_clean.xlsx`** | **563** |
| T1-Scans auf der Festplatte | 581 |
| − Scans ohne verwendbare Labelzeile | −20 |
| **Nutzbare Personen (Scan + Label)** | **561** |

Die in der Projektliste genannten «619 Bilder» sind die Zeilen der rohen Labeltabelle, nicht die Anzahl Scans.

**Verteilung (561 Personen):** Alter 20–86 Jahre (Mittel 48.6, SD 16.5); 311 Frauen, 250 Männer.

| Altersgruppe | 20–29 | 30–39 | 40–49 | 50–59 | 60–69 | 70+ |
|---|---|---|---|---|---|---|
| Personen | 101 | 99 | 89 | 98 | 117 | 57 |
| Anteil Frauen | 55 % | 39 % | 54 % | 61 % | 61 % | 65 % |

**Wichtigste Befunde der Datensatzanalyse** (Notebook 01):

- Die Gruppe 70+ ist halb so gross wie die anderen; das Geschlechterverhältnis hängt vom Alter ab.
- **Spital und Alter sind verknüpft:** IOP-Personen sind im Mittel 42 Jahre alt, Guys-Personen 51; bei IOP gibt es keine Männer zwischen 50 und 59.
- Die Spitäler unterscheiden sich technisch: IOP-Rohintensitäten sind ~7× höher, IOP-Scans haben 146 statt 150 Schichten, HH zeigt mehr Hals, Köpfe sind bis zu 14° unterschiedlich geneigt.
- Daraus folgt ein **Shortcut-Risiko**: Ein Netz könnte «IOP-Scan → eher jung» lernen statt Hirnalterung. Die Vorverarbeitung entfernt die technischen Unterschiede, soweit möglich; der Rest wird über Split, Augmentation und Auswertung pro Spital adressiert.

## Pipeline im Überblick

```
IXI.xls ──clean.py──► dataset_clean.xlsx ─┐
                                          ├─ data.py: Scans + Labels verknüpfen (561 Personen)
IXI-T1/*.nii.gz ──────────────────────────┘         │
                                                     ▼
                                    split.py: 20 % Test + 5 Folds, stratifiziert
                                                     │
                                                     ▼
              preprocess.py: RAS → 2 mm → rigide Registrierung → 96×120×88 → Normalisierung
                                                     │  (einmalig, Cache als float16 .npy)
                                                     ▼
              dataset.py: Dataset/DataLoader, balancierter Sampler, Alter standardisiert
                                                     │
                              augment.py (nur Training) ─┤
                                                     ▼
              models.py: 3D-ResNet-18 / SFCN-artiges CNN ──► Alter (Jahre) + Geschlecht (Logit)
                                                     │
                                                     ▼
              losses.py: L1(Alter) + 0.5 · BCEWithLogits(Geschlecht)    metrics.py: MAE, bal. MAE, AUC …
```

## Methodik

### 1. Bereinigung der Labels (`data/dataset/clean.py`)

Regelbasiert und reproduzierbar, jede Änderung steht im Tabellenblatt `cleaning_log` von `data/dataset_clean.xlsx`:

1. Zeilen ohne Alter entfernen (Alter ist die Zielgrösse).
2. Alter gegen *Scandatum − Geburtsdatum* prüfen (alle stimmig).
3. Doppelte IDs: übereinstimmende Zeilen zusammenführen (vollständigste Zeile behalten); widersprüchliche Zeilen → Person entfernen, da das richtige Label unbekannt ist.
4. Code `0` («unbekannt») in Grösse, Gewicht und Kategorien durch leere Zellen ersetzen; unmögliche Werte (z. B. 1520 cm, 960 kg) leeren.
5. Geburtsdatum als echtes Datum speichern.

`src/brainage/data.py` verknüpft die bereinigte Tabelle mit den Scan-Dateien (ID und Spital aus dem Dateinamen, z. B. `IXI031-Guys-0797-T1.nii.gz`) und bricht mit einer klaren Fehlermeldung ab, wenn die Tabelle nicht bereinigt ist. Die Bereinigungsregeln existieren damit nur an einer Stelle.

### 2. Split (`src/brainage/split.py`)

- **Testset 20 % (113 Personen)**, einmal abgetrennt und erst ganz am Schluss verwendet.
- **5-fache Kreuzvalidierung** auf den übrigen 448 Personen (je 358–359 Training / 89–90 Validierung). Bei wenigen hundert Beispielen ist ein einzelnes Validierungsset zu klein und zu zufällig.
- **Stratifiziert nach Altersgruppe × Geschlecht × Spital.** Zellen mit weniger als 7 Personen (z. B. IOP-Männer 50–59) fallen auf den gröberen Schlüssel Altersgruppe × Geschlecht zurück (37 Personen).
- Fester Seed (42); die Zuordnung steht in `data/subjects.csv`, damit alle im Team auf identischen Splits arbeiten. IXI hat einen Scan pro Person, der Split ist damit automatisch personenbasiert.

Jeder Split hat dasselbe Profil: Durchschnittsalter 47.4–49.2 Jahre, 54–57 % Frauen, 8–11 Personen über 70, 10–13 IOP-Personen.

### 3. Vorverarbeitung (`src/brainage/preprocess.py`, `scripts/prepare_data.py`)

Deterministisch, einmal pro Scan, Ergebnis als `float16`-Array im Cache (`data/cache/`, ~2 MB pro Scan, 1.1 GB total):

| Befund | Massnahme | Transform |
|---|---|---|
| Alle Scans sagittal gespeichert (PSR) | Reorientierung nach RAS | `Orientationd` |
| Schichtanzahl verrät das Spital | Resampling auf 2 mm isotrop | `Spacingd` |
| Unterschiedlicher Bildausschnitt und Kopfneigung | **rigide Registrierung** (Rotation + Verschiebung, SimpleITK, Mutual Information) auf eine Vorlage aus 45 Trainingspersonen (15 pro Spital, nie Testdaten); Ausgabe in einem festen Gitter von **96 × 120 × 88 Voxeln** (192 × 240 × 176 mm). Rigide statt affin, damit die Kopfgrösse als Merkmal fürs Geschlecht erhalten bleibt | `RigidToTemplated` |
| IOP-Intensitäten ~7× höher | Kopfmaske, Clipping bei Perzentil 0.5/99.5, z-Score mit den Kopfvoxeln des jeweiligen Scans; Luft auf konstant −3 (sonst wäre die Luft pro Spital verschieden hell) | `HeadNormalized` |

Alle Statistiken stammen aus dem jeweiligen Scan selbst, es fliesst keine Information zwischen Personen oder Splits. **Verbleibende Einschränkung:** Am Scanner-Kontrast (z. B. 3 T vs. 1.5 T) lässt sich das Spital auch nach der Normalisierung noch erkennen (Notebook 02). Das lässt sich durch Vorverarbeitung nicht entfernen und wird über Augmentation und Auswertung pro Spital behandelt.

### 4. Data Augmentation (`src/brainage/augment.py`, nur Training)

| Art | Transformationen | Begründung |
|---|---|---|
| Geometrisch | Rotation ±10°, Verschiebung ±8 mm, Skalierung ±5 %, Links-rechts-Spiegelung | Kopfposition variiert; Gehirn annähernd symmetrisch; Skalierung klein, weil Kopfgrösse ein Geschlechtsmerkmal ist |
| Fotometrisch | Gamma-Kontrast 0.8–1.2, Bias Field, Gaussian Noise, leichte Unschärfe | andere Scanner, Inhomogenitäten; wirkt gegen den Scanner-Shortcut |
| Bewusst nicht | elastische Verformung | Alter zeigt sich als Atrophie und grössere Ventrikel; eine Verformung würde genau dieses Signal verfälschen, das Label wäre dann nicht mehr korrekt |

### 5. Umgang mit Ungleichgewicht (`src/brainage/dataset.py`)

Kein Undersampling (es würde 39–57 % der Daten kosten). Stattdessen ein `WeightedRandomSampler` mit Gewicht 1 / (Grösse der Zelle Altersgruppe × Geschlecht): Jede der 12 Zellen wird pro Epoche gleich oft gezogen, z. B. Männer über 70 rund 2.3× so oft wie ihrem Anteil entspricht, jedes Mal mit anderer Augmentation. Das Alter wird mit Mittelwert und SD der jeweiligen Trainings-Fold standardisiert.

### 6. Modelle (`src/brainage/models.py`)

Beide Netze haben dieselben zwei Köpfe: Dropout → `Linear(→1)` fürs Alter und `Linear(→1)` für den Geschlechts-Logit.

| Modell | Rolle | Parameter | Aufbau |
|---|---|---|---|
| 3D-ResNet-18 (MONAI) | Baseline mit bestehendem Modell | 33.0 M | Residual-Blöcke in der MedicalNet-Architektur; vortrainiert mit MedicalNet-Gewichten (Transfer Learning) oder von Grund auf |
| SFCN-artiges CNN | eigenes Modell | 2.9 M | 5 × (Conv 3³ → BatchNorm → MaxPool → ReLU), Conv 1³, Global Average Pooling, Dropout 0.5 |

### 7. Loss (`src/brainage/losses.py`)

`L = L1(Alter, standardisiert) + 0.5 · BCEWithLogits(Geschlecht)`

- **L1 statt MSE:** robust gegenüber einzelnen Ausreissern (MSE gewichtet einen Fehler von 4 Jahren 16× so stark wie einen von 1 Jahr) und optimiert direkt den berichteten MAE.
- **Logits in den Loss:** keine Sigmoid-Schicht im Modell; `BCEWithLogitsLoss` rechnet sie numerisch stabil intern.
- Das Gewicht 0.5 ist ein Hyperparameter für die Parameterstudie.

### 8. Metriken und Baselines (`src/brainage/metrics.py`)

| Aufgabe | Metriken |
|---|---|
| Alter | **altersgruppen-balancierter MAE** (Hauptmetrik: Mittel der sechs Gruppen-MAEs), MAE, RMSE, Pearson r, mittlerer Fehler pro Altersgruppe (zeigt den Zug zum Mittelwert) |
| Geschlecht | Sensitivität (Frauen als Frauen erkannt) und Spezifität (Männer als Männer erkannt), balanced Accuracy (Mittel der beiden), Accuracy, ROC-AUC; positive Klasse: weiblich. Beide Fehler sind für uns gleich schlimm, deshalb wollen wir beide Werte hoch |
| Untergruppen | alle Metriken zusätzlich pro Spital, Geschlecht und Altersgruppe |

Triviale Baselines auf den 5 Validierungs-Folds, die jedes Modell klar schlagen muss:

| Baseline | balancierter MAE | MAE | Geschlecht |
|---|---|---|---|
| immer Durchschnittsalter der Trainings-Fold | 15.0 J. | 14.5 J. | – |
| immer häufigstes Geschlecht (weiblich) | – | – | 55 % Accuracy, 50 % balanced Accuracy |

Der konstante Alters-Tipp liegt bei 40–49-Jährigen nur ~4 Jahre daneben, bei 20–29-Jährigen ~23 und bei über 70-Jährigen ~27 Jahre. Deshalb ist der balancierte MAE die Hauptmetrik.

### 9. Training und Auswertung (`src/brainage/train.py`, `src/brainage/evaluate.py`)

| Einstellung | Wert |
|---|---|
| Optimierer | AdamW, Weight Decay 1e-4; Lernrate Köpfe 1e-3, vortrainierter Backbone 1e-4; Netze ohne Vortraining 3e-4 |
| Schedule | 5 Epochen Warm-up, dann Cosine Decay auf 1 % |
| Epochen | max. 100; Early Stopping mit Patience 25, frühestens ab Epoche 30 |
| Modellauswahl | beste Validierungs-Epoche nach altersgruppen-balanciertem MAE |
| Batch | 8 (in der Parameterstudie zusätzlich 4 und 16), Mixed Precision auf der GPU |
| Seeds | Split-Seed 42 fest; Trainings-Seed 42, zusätzlich 43/44 zur Messung der Streuung |

Jede Fold schreibt nach `runs/<name>/fold<k>/`: `config.json`, `history.csv` (eine Zeile pro Epoche), `best.pt`, `last.pt` (kompletter Zustand inkl. Optimierer und Zufallsgeneratoren, damit ein abgebrochener Colab-Lauf weiterläuft) und `val_predictions.csv`. Modelle werden auf den **Out-of-Fold-Vorhersagen** verglichen (jede Entwicklungsperson genau einmal von einem Modell vorhergesagt, das sie nicht gesehen hat). Am Schluss sagt ein Ensemble der fünf Fold-Modelle das Testset einmalig vorher, mit und ohne lineare Bias-Korrektur (gegen den Zug zum Durchschnittsalter, angepasst nur auf den Out-of-Fold-Daten).

### 10. Pre-flight-Check (Notebook 03)

Vor dem echten Training: ResNet-18 ohne Augmentation und Dropout auf einem festen Batch von 10 Trainings-Scans, Lernrate 3e-4. Nach 60 Schritten liegt der Fehler im Evaluationsmodus bei rund 5 Jahren und 100 % beim Geschlecht; die Pipeline lernt also. Zwei Vorversuche gehören zum Ergebnis: Mit wechselnden 5er-Batches und mit Lernrate 1e-3 sprangen die Werte im Evaluationsmodus stark (bis 48 Jahre), weil die laufenden BatchNorm-Statistiken nicht mitkommen. Daraus folgt: Batchgrösse ≥ 8 bzw. Gradient Accumulation, für Netze ohne Vortraining Lernrate 3e-4, Validierung immer mit `model.eval()`.

## Projektstruktur

```
DeepLearning_AgeClassification/
├── data/
│   ├── dataset/
│   │   ├── IXI.xls               rohe IXI-Labeltabelle (619 Zeilen)
│   │   └── clean.py              Bereinigung → dataset_clean.xlsx
│   ├── dataset_clean.xlsx        bereinigte Labels (563 Personen) + cleaning_log
│   ├── subjects.csv              561 Personen mit Split-Zuordnung (test, fold0–fold4)
│   ├── img/IXI-T1/               Rohscans *.nii.gz            (nicht im Repo)
│   └── cache/                    Vorlage + vorverarbeitete Volumen (nicht im Repo)
├── notebooks/
│   ├── 01_dataset_analysis.ipynb             Bewertungspunkt 1
│   ├── 02_preprocessing_and_split.ipynb      Bewertungspunkt 2
│   ├── 03_augmentation_metrics_loss.ipynb    Bewertungspunkte 3–7, Pre-flight
│   ├── 04_train_colab.ipynb                  Training in Colab, Lernkurven, Out-of-Fold, Test
│   └── BrainAge_Handin.ipynb                 Abgabe: alles in einem Notebook (Code, Outputs, Journal, Punkte 1–11)
├── reports/figures/              alle Abbildungen der Notebooks (PNG)
├── runs/                         Checkpoints und Verläufe der Trainingsläufe (nicht im Repo)
├── scripts/
│   ├── prepare_data.py           Split + Vorlage + Cache erzeugen
│   ├── pack_cache.py             Cache, Tabellen und 3 Beispielscans als ZIP für Google Drive
│   ├── build_handin_notebook.py  baut BrainAge_Handin.ipynb aus den Modulen in src/
│   └── train.py                  Trainingsläufe von der Kommandozeile
├── src/brainage/
│   ├── data.py                   Scans indexieren, mit Labels verknüpfen
│   ├── split.py                  stratifizierter Test-/CV-Split
│   ├── preprocess.py             Reorientierung, Resampling, Registrierung, Normalisierung
│   ├── augment.py                Augmentation fürs Training
│   ├── dataset.py                Dataset, DataLoader, balancierter Sampler, AgeScaler
│   ├── models.py                 3D-ResNet-18, SFCN-artiges CNN
│   ├── losses.py                 AgeSexLoss
│   ├── metrics.py                Metriken pro Gesamt und Untergruppe
│   ├── train.py                  Trainingsloop: AMP, Early Stopping, Checkpoints, Fortsetzen
│   ├── evaluate.py               Out-of-Fold, Bias-Korrektur, Test-Ensemble
│   └── analysis.py               Fehleranalyse (pro Gruppe, Spital-Check) und Grad-CAM
└── requirements.txt
```

Die gesamte Logik liegt im Paket `src/brainage`. Notebooks und Skripte rufen es nur auf, damit lokal und in Colab derselbe Code läuft.

## Setup und Ausführung

### Lokal

```bash
python -m venv .venv
source .venv/Scripts/activate     # Windows (Git Bash); PowerShell: .venv\Scripts\Activate.ps1; Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # oder CUDA-Build von pytorch.org
pip install -r requirements.txt
```

`torch` steht bewusst nicht in `requirements.txt`: Colab bringt eine eigene CUDA-Version mit, lokal wird der passende Build von pytorch.org installiert. Getestet mit Python 3.13, PyTorch 2.15 (CPU) und MONAI 1.6.

**Daten ablegen:** die T1-Scans aus dem Team-Drive nach `data/img/IXI-T1/` kopieren. Danach:

```bash
python data/dataset/clean.py          # nur nötig, wenn sich IXI.xls ändert
python scripts/prepare_data.py        # Split, Vorlage und Cache (~30 min auf einer Laptop-CPU)
```

`prepare_data.py` überspringt bereits gecachte Scans; `--overwrite` baut alles neu, `--workers N` setzt die Anzahl Prozesse. Danach laufen die Notebooks 01–03 der Reihe nach.

### Training

Lokal (oder auf jedem Rechner mit GPU):

```bash
python scripts/train.py --name B0_seed42 --folds 0 --epochs 60
```

Alle Felder von `TrainConfig` sind als Optionen verfügbar (z. B. `--model sfcn`, `--no-pretrained`, `--lr`, `--aug-strength`, `--seed`, `--max-minutes`). Fertige Folds werden übersprungen, abgebrochene setzen bei `last.pt` fort.

### Abgabe-Notebook (`notebooks/BrainAge_Handin.ipynb`)

Ein eigenständiges Colab-Notebook mit dem gesamten Code (aus den Modulen in `src/brainage/` übernommen, kein Repo-Klon und kein Token nötig) und dem Experimentierjournal, gegliedert nach den 11 Bewertungspunkten.

1. `brainage_cache.zip` (von `scripts/pack_cache.py`) in einen Drive-Ordner legen und `DRIVE_DIR` in der ersten Zelle darauf setzen (bei einem geteilten Ordner eine Verknüpfung in «Meine Ablage» anlegen).
2. Notebook in Colab mit GPU öffnen (T4 reicht, A100 ist schneller), in der ersten Zelle `ROLE` setzen und alles ausführen:
   - `A`: ResNet-18 mit MedicalNet, 5 Folds (Punkte 6 + 8)
   - `B`: eigenes SFCN-artiges Modell, 5 Folds (Punkte 7 + 8)
   - `C`: Parameterstudien auf Fold 0 (Transfer Learning, Lernrate, Augmentation, Seed; Punkt 9)
   - `D`: Batchgrösse 4 und 16 sowie Breite und Tiefe des eigenen Modells auf Fold 0 (Punkte 7 + 9)
   - `NONE`: nichts trainieren, nur die Auswertung zeigen
3. Alle Läufe landen im gemeinsamen `runs/`-Ordner; die Abschnitte 8–11 werten alles aus, was dort liegt. `RUN_TEST = True` genau einmal am Schluss.

Nach Änderungen an einem Modul: `python scripts/build_handin_notebook.py` baut das Notebook neu. **Achtung:** Das Skript schreibt das Notebook ohne Outputs. Die abgegebene Version mit Outputs stammt aus Colab (nach einem Lauf mit `ROLE = "NONE"` heruntergeladen).

### Google Colab

Alle Notebooks erkennen Colab automatisch, binden Google Drive ein und installieren fehlende Pakete. Für das Training:

1. Lokal `python scripts/pack_cache.py` → `data/brainage_cache.zip` (~1.1 GB) und ins Team-Drive laden.
2. `notebooks/04_train_colab.ipynb` mit GPU-Laufzeit (T4) öffnen, im ersten Block `RUN_NAME`, `FOLDS`, `CONFIG` und `DRIVE_DIR` setzen, alle Zellen ausführen.
3. Das Notebook entpackt den Cache auf die schnelle lokale Platte (`/content/data`) und schreibt die Checkpoints ins Drive (`runs/`). Nach einem Abbruch dieselbe Zelle erneut starten.

Das Repo ist öffentlich und kann ohne Token geklont werden. MedicalNet-Gewichte lädt MONAI beim ersten Lauf von Hugging Face.

### Externe Tools

- [ITK-SNAP](https://www.itksnap.org/pmwiki/pmwiki.php): 3D-Viewer für MRT-Volumen. Damit haben wir zu Beginn die Bildqualität der Scans angeschaut. Zusätzlich haben wir die Daten von Hand geprüft: Wir haben die IDs in der Excel-Tabelle mit den Bilddateien verglichen (gehört jede ID zu einem Bild?) und nach Duplikaten gesucht.
- [MONAI](https://github.com/Project-MONAI/MONAI): Laden und Transformieren medizinischer 3D-Bilder.
- [SimpleITK](https://simpleitk.org/): rigide Registrierung.

## Bezug zum Bewertungsraster

Alle Punkte sind im Abgabe-Notebook umgesetzt, jeweils mit Code, Ausgabe und Journal-Eintrag.

| Nr. | Punkt | Was wir gemacht haben | Notebook |
|---|---|---|---|
| 1 | Datensatzanalyse | Verteilung nach Alter, Geschlecht und Spital, Grafiken, 8 Befunde mit Konsequenz | Abschnitt 1 |
| 2 | Datenaufbereitung und Splitting | Bereinigung der Labels, Vorverarbeitung, stratifizierter Split (Altersgruppe × Geschlecht × Spital), balancierter Sampler | Abschnitt 2 |
| 3 | Wahl der Metriken | balancierter MAE fürs Alter; Sensitivität, Spezifität, balanced Accuracy und AUC fürs Geschlecht; triviale Baselines | Abschnitt 3 |
| 4 | Data-Augmentation-Strategie | geometrisch + fotometrisch, auf der GPU; Wirkung in Studie P3 gemessen | Abschnitt 4 |
| 5 | Wahl der Lossfunktion | L1 + 0.5 · BCEWithLogits, mit Begründung und Beispiel | Abschnitt 5 |
| 6 | Modellwahl / Baseline | 3D-ResNet-18 mit MedicalNet-Gewichten (Transfer Learning), Architekturtabelle | Abschnitt 6/7 |
| 7 | Eigenes Modell-Design | SFCN-artiges CNN, selbst gebaut, Architekturtabelle; Breite und Tiefe getestet (S1, S2) | Abschnitte 6/7 und 9.2 |
| 8 | Performanceanalyse und Vergleich | Out-of-Fold-Vergleich, Lernkurven, Konfusionsmatrix und ROC-Kurve, gepaarter Test | Abschnitt 8 |
| 9 | Parameterstudien | Transfer Learning, Lernrate, Augmentation, Seed (Rauschniveau), Batchgrösse, Breite/Tiefe | Abschnitt 9 |
| 10 | Fehleranalyse | Fehler pro Altersgruppe, Spital, Geschlecht; grösste Fehler mit Bildern; falsch klassifiziertes Geschlecht; Kopfgrössen-Baseline; Bias-Korrektur | Abschnitt 10 |
| 11 | Bonus: Explainability | Grad-CAM für Alter und Geschlecht | Abschnitt 11 |

## Ergebnisse

Alle Werte stammen aus dem Abgabe-Notebook. Verglichen haben wir die Modelle auf den Out-of-Fold-Vorhersagen (448 Personen); das Testset (113 Personen) haben wir nur einmal ganz am Schluss ausgewertet.

**Modellvergleich (Out-of-Fold, 448 Personen)**

| | ResNet-18 (MedicalNet) | eigenes SFCN-Modell |
|---|---|---|
| balancierter MAE | 6.58 J. | **5.54 J.** |
| MAE / RMSE | 6.61 / 8.39 J. | 5.48 / 7.08 J. |
| Pearson r | 0.86 | 0.90 |
| Geschlecht: balanced Accuracy | 98 % | 98 % |
| Geschlecht: Sensitivität / Spezifität | 100 % / 97 % | 100 % / 97 % |
| Geschlecht: AUC | 1.00 | 1.00 |

Das eigene Modell ist im Schnitt 1.04 Jahre besser (Bootstrap-95-%-Intervall 0.61–1.46 J., Wilcoxon p = 5·10⁻⁷) und hat 11× weniger Parameter. Deshalb ist es unser finales Modell.

**Testset (113 Personen, Ensemble der 5 Fold-Modelle, einmal ausgewertet)**

| Metrik | Wert |
|---|---|
| balancierter MAE | 5.08 J. |
| MAE / RMSE | 4.95 / 6.49 J. |
| Pearson r | 0.92 |
| Geschlecht: Accuracy / balanced Accuracy | 99 % / 99 % |
| Geschlecht: Sensitivität / Spezifität | 100 % / 98 % |
| Geschlecht: AUC | 1.00 |

Zum Vergleich: der konstante Tipp (Durchschnittsalter) liegt bei 15.0 Jahren balanciertem MAE.

**Parameterstudien (ResNet-18, Fold 0, Referenz P0 = 7.79 J., Rauschniveau ca. 0.2 J.)**

| Lauf | Änderung | vs. P0 |
|---|---|---|
| P1 | ohne Vortraining | −0.35 J. |
| P2 | Lernrate ÷ 3 | −0.08 J. |
| P3 | ohne Augmentation | +0.50 J. (Overfitting ab Epoche 9) |
| P4 | anderer Seed | −0.20 J. (= Rauschniveau) |
| P5 | Batchgrösse 4 | +0.15 J. |
| P6 | Batchgrösse 16 | +0.08 J. |

**Design des eigenen Modells (Fold 0):** halbe Breite (0.74 M Parameter) +0.16 J., also im Rauschen; nur 4 statt 5 Blöcke +0.84 J., also klar schlechter. Die Tiefe ist wichtiger als die Breite.

**Fehleranalyse (kurz)**

- Zug zum Mittelwert: Junge werden zu alt geschätzt (20–29: +4.7 J.), Alte zu jung (70+: −4.2 J.). Die Bias-Korrektur behebt das, macht den Test-MAE aber schlechter (5.58 J.).
- Keine Hinweise auf einen Spital-Shortcut: die Abweichungen pro Spital wechseln je nach Altersgruppe das Vorzeichen.
- Falsches Geschlecht bei 7 von 448 Personen (Out-of-Fold) und 1 von 113 (Test). Die falsch klassifizierten Männer haben eher kleine Köpfe, die falsch klassifizierte Frau den grössten Kopf aller Frauen. Nur mit dem Kopfvolumen erreicht eine logistische Regression 88 % balanced Accuracy, das CNN 98 %.
- Grad-CAM: Fürs Alter liegt der wichtigste Bereich ausserhalb des Gehirns (Schädelbasis/oberer Hals bzw. Gesicht), im Gehirn selbst sind die Werte tief. Fürs Geschlecht ist der Rand des Kopfes am wichtigsten, also Grösse und Form des Kopfes. Das Modell nutzt also auch Gewebe ausserhalb des Gehirns; ein Training mit Skull-Stripping wäre der nächste Schritt. Achtung: MONAIs `GradCAM` skaliert die Karte standardmässig umgekehrt (grösster Wert → 0). Das haben wir bemerkt und skalieren die Karte jetzt selbst (1 = am wichtigsten).

**Einschränkungen:** nur 561 Personen aus drei Londoner Spitälern, keine externen Testdaten, Parameterstudien nur auf einer Fold mit einem Seed.

## Quellen

- IXI Dataset, brain-development.org (Information eXtraction from Images, Imperial College London).
- Peng, H. et al. (2021). *Accurate brain age prediction with lightweight deep neural networks.* Medical Image Analysis, 68. (SFCN)
- Chen, S., Ma, K., Zheng, Y. (2019). *Med3D: Transfer Learning for 3D Medical Image Analysis.* arXiv:1904.00625. (MedicalNet)
- Cardoso, M. J. et al. (2022). *MONAI: An open-source framework for deep learning in healthcare.* arXiv:2211.02701.
