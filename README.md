# Détection de la fibrillation auriculaire à partir des intervalles RR

> Mémoire de master recherche, ENSIT. Conception et optimisation d'une architecture hybride **CNN-LSTM** pour détecter la fibrillation auriculaire (FA) à partir de séquences de 60 **intervalles RR**, c'est-à-dire les durées entre battements successifs.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Présentation

La fibrillation auriculaire est l'une des arythmies cardiaques les plus fréquentes et un facteur de risque d'AVC. Travailler sur les seuls intervalles RR, plutôt que sur l'ECG complet, réduit fortement la quantité de données à traiter.

L'étude compare quatre familles de modèles :

- le **CNN-LSTM** ;
- un **CNN seul** ;
- un **LSTM seul** ;
- un modèle de référence en **gradient boosting**, fondé sur des descripteurs de variabilité de la fréquence cardiaque (HRV).

Les hyperparamètres ont été réglés avec **Optuna** en **validation croisée imbriquée par patient** : aucun patient n'apparaît à la fois dans l'entraînement et dans le test d'un même pli. L'évaluation porte sur les bases AFDB et LTAFDB. Dans la version publiée ici, cette recherche imbriquée et l'évaluation sur LTAFDB concernent le CNN-LSTM et le gradient boosting ; le CNN seul et le LSTM seul sont évalués sur AFDB avec une configuration fixe.

Le projet explore aussi une inférence efficace sur CPU grâce à **ONNX** et à la quantification **INT8**, ainsi qu'un tableau de bord **React + FastAPI** pour analyser les prédictions patient par patient et comparer les modèles.

## Ce que contient ce dépôt

Ce dépôt couvre les travaux sur **AFDB et LTAFDB**. Le mémoire est allé plus loin par la suite.

| Élément | Dans ce dépôt |
|---|---|
| Code : données, modèles, entraînement, évaluation, compression | Oui |
| Résultats enregistrés de la première campagne (JSON, CSV, scores hors pli) | Oui, dans [`reports/`](reports/) |
| Résultats de la campagne optimisée | Synthèse dans [`docs/optimization.md`](docs/optimization.md) |
| Tableau de bord React + FastAPI et démo Streamlit | Oui (code) |
| Sources LaTeX du mémoire | Oui, dans une version antérieure à l'extension Icentia11k |
| Jeux de données | Non ; AFDB et LTAFDB se téléchargent avec `make data` |
| Poids entraînés | Non ; ils sont à régénérer |
| Extension Icentia11k | Non |

**Suite des expériences du mémoire.** L'entraînement a été enrichi de 293 patients d'Icentia11k, et les modèles ont été vérifiés sur une cohorte de confirmation distincte de 100 patients jamais vus auparavant. Le code et les résultats de cette extension ne sont pas publiés ici : les chiffres ci-dessous ne la concernent pas.

## Données

| Base | Rôle | Patients | Fenêtres de 60 RR | Fenêtres positives |
|---|---|---:|---:|---:|
| [MIT-BIH AFib DB](https://physionet.org/content/afdb/) (AFDB) | Entraînement et validation interne par patient | 25 | 40 613 | 43,6 % |
| [Long-Term AFib DB](https://physionet.org/content/ltafdb/) (LTAFDB) | Évaluation externe | 84 | 299 727 | 58,1 % |

Dans cette version, la classe positive regroupe la fibrillation et le flutter auriculaires. L'extraction des RR, le choix des bases et leurs limites sont décrits dans [`docs/datasets.md`](docs/datasets.md).

## Résultats

La mesure principale est le **F1 moyen par patient**. Elle exclut les patients dont toutes les fenêtres appartiennent à une seule classe : 23 patients sur 25 sont notés sur AFDB, 62 sur 84 sur LTAFDB.

### Campagne optimisée (v2)

| Modèle | AFDB, seuil 0,5 | LTAFDB, seuil 0,5 |
|---|---:|---:|
| CNN-LSTM | 0,856 | 0,832 |
| HRV + gradient boosting | 0,893 | 0,833 |

Avec un seuil choisi sur les plis internes, le CNN-LSTM atteint 0,865 sur AFDB. LTAFDB n'a servi ni au choix des hyperparamètres ni à celui des seuils.

**Ces résultats ne montrent pas de supériorité du CNN-LSTM sur le gradient boosting.** Les cohortes sont petites et l'évaluation est rétrospective. Le protocole, les intervalles de confiance et les limites figurent dans [`docs/optimization.md`](docs/optimization.md).

### Première campagne

Ces résultats sont conservés pour la traçabilité et proviennent des fichiers de [`reports/`](reports/). Ils utilisent une validation croisée à 5 plis par patient sur AFDB, au seuil 0,5, avec un protocole antérieur à la validation imbriquée. Ils ne sont donc pas directement comparables à ceux de la v2.

| Modèle | F1 patient | F1 fenêtre | AUROC | Source |
|---|---:|---:|---:|---|
| Règle sur le coefficient de variation | 0,635 | 0,814 | 0,906 | `phase2_baselines_w60.json` |
| HRV + Random Forest | 0,850 | 0,933 | 0,988 | `phase2_baselines_w60.json` |
| HRV + gradient boosting | 0,883 | 0,953 | 0,992 | `phase2_baselines_w60.json` |
| CNN seul | 0,653 | 0,853 | 0,930 | `phase2_baselines_w60.json` |
| LSTM seul | 0,631 | 0,811 | 0,922 | `phase2_baselines_w60.json` |
| CNN-LSTM, environ 100 k paramètres | 0,717 | 0,894 | 0,971 | `phase4_results.json` |
| CNN-LSTM, environ 30 k paramètres | 0,680 | 0,881 | 0,959 | `phase4b_results.json` |

Le score par fenêtre est nettement plus élevé que le score par patient : les deux ne doivent pas être confondus lors d'une comparaison avec d'autres travaux. Les corrections apportées ensuite au protocole sont détaillées dans [`docs/reliability.md`](docs/reliability.md).

### Inférence sur CPU

Mesures de la campagne v2 pour une fenêtre, sur le processeur de développement avec quatre threads :

| Format | Latence médiane moyenne |
|---|---:|
| PyTorch FP32 | 0,271 ms |
| PyTorch INT8 | 0,409 ms |
| ONNX Runtime FP32 | 0,040 ms |

La quantification INT8 réduit les poids de l'ensemble de cinq modèles de 665,54 à 293,29 Kio, avec un F1 patient presque inchangé. Ici, elle réduit la taille mais pas la latence ; le gain de vitesse vient d'ONNX Runtime. Aucune mesure n'a été faite sur montre connectée ou microcontrôleur.

## Installation

Prérequis : Python 3.11 ou plus et [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AbdelmalekAbed/afib-detection-rr-intervals.git
cd afib-detection-rr-intervals

make setup    # environnement Python et dépendances
make data     # téléchargement d'AFDB et LTAFDB, puis construction des fenêtres
make train    # entraînement du CNN-LSTM
make test     # tests unitaires
```

`make train` utilise la configuration par défaut, dont le budget de recherche est réduit. Les commandes de la campagne v2 sont dans [`docs/optimization.md`](docs/optimization.md), celles de l'évaluation dans [`docs/reliability.md`](docs/reliability.md). `make help` liste les principales cibles.

Pour figer les versions exactes des dépendances, installer [`requirements-lock.txt`](requirements-lock.txt) (Python 3.12).

## Interfaces

Les deux interfaces s'exécutent en local et ont besoin d'artefacts qui ne sont pas versionnés. Elles ne fonctionnent donc pas entièrement juste après un clone.

- **AFib Lab (React + FastAPI)** : synthèse, exploration par patient, comparaison du CNN-LSTM et du gradient boosting, compression, généralisation et laboratoire RR avec inférence ONNX. Il faut d'abord produire les artefacts de la campagne v2, puis suivre [`docs/interface.md`](docs/interface.md). L'application s'ouvre ensuite sur `http://127.0.0.1:8000` avec `make web`.
- **AFib Sandbox (Streamlit)** : démo de la première campagne, lancée avec `make demo`. Les fichiers requis sont listés dans [`app/README.md`](app/README.md).

## Notebooks

| Sujet | Notebook |
|---|---|
| Exploration des données | [`01_eda.ipynb`](notebooks/01_eda.ipynb) |
| Modèles de référence | [`02_baselines.ipynb`](notebooks/02_baselines.ipynb) |
| CNN-LSTM, Optuna et ablation | [`03_ablation.ipynb`](notebooks/03_ablation.ipynb) |
| Régularisation sur fenêtres de 60 RR | [`04_phase35_w60.ipynb`](notebooks/04_phase35_w60.ipynb) |
| Compression | [`05_phase4_compression.ipynb`](notebooks/05_phase4_compression.ipynb) |
| Transfert d'AFDB vers LTAFDB | [`06_phase5_cross_dataset.ipynb`](notebooks/06_phase5_cross_dataset.ipynb) |

## Structure

```
├── src/          # données, descripteurs HRV, modèles, entraînement, évaluation, API
├── scripts/      # téléchargement, expériences, compression, analyses
├── configs/      # configurations YAML
├── notebooks/    # exploration et première campagne
├── web/          # tableau de bord React
├── app/          # démo Streamlit
├── tests/        # tests Python
├── docs/         # données, protocole, optimisation, interface
├── reports/      # résultats et figures de la première campagne
└── report/       # sources LaTeX du mémoire
```

Le mémoire se compile avec `make report-pdf` ; voir [`report/README.md`](report/README.md).

## Avertissement médical

Ce projet est destiné à la **recherche et à l'enseignement uniquement**. Il ne constitue **pas un dispositif médical**, n'a pas fait l'objet d'une validation clinique et ne doit pas servir à un diagnostic ou à une décision médicale.

## Licence

[MIT](LICENSE)
