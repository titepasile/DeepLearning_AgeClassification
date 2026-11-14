# DeepLearning_AgeClassification

### Einführung

Im Rahmen unseres Deep Learning Projekts werden 3D-Magnetresonanztomographie-Daten (MRT) des menschlichen Gehirns analysiert. In unserem verwendeten Datensatz handelt es sich um dreidimensionale Volumendaten im atypischen Datenformat **Neuroimaging Informatics Technology Initiative** (*NIfTI*).

Als Datengrundlage dient uns das IXI Dataset (**Source:** *brain-development.org*), aus welchem wir spezifisch die **T1-gewichteten** Daten verwenden.

Das standardmässige Deep-Learning Framework PyTorch ist primär auf 2D Bilder ausgelegt, weswegen wir für die medizinische Bildverarbeitung unseres 3D-Datasets das spezifische **Framework MONAI** in Kombination mit PyTorch anwenden.

### Zielsetzung

Ziel dieses Projekt ist anhand eines regressionsgestützten CNN das Alter des Patienten anhand der Gehirnstruktur im MRT vorherzusagen und klassifikationsgestützt das MRT anhand Geschlecht (oder machen wir noch mehr als das?) korrekt zu kategorisieren.

### Setup & Abhängigkeiten

Das Projekt erfordert für die dreidimensionalen MRT scans eine spezifische Entwicklungsumgebung.

**Externe Tools**
- ITK-SNAP Home (3D Datenvisualisierung und manuelle Analyse der MRT-Datensätze), Download: https://www.itksnap.org/pmwiki/pmwiki.php

**Python-Packages**
- Project Medical Open Network for AI (MONAI, Brücke zwischen PyTorch und MRT-Volumendaten), Documentation & Download: https://github.com/project-monai)


### 1. Datensatzanalyse

Wir verwenden für unser Projekt das [T1-gewichtete](https://drive.google.com/drive/folders/1puGPP0X4B0zAWCUHPMoq6WB5ZMjP9Ss_?usp=drive_link) Datatset. TBA




