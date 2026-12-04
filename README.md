# ML Project — Prédiction et segmentation du churn client

Projet du cours **Machine Learning Techniques**, réalisé en trinôme.

## Équipe
| Membre | Rôle |
|---|---|
| Reda Tizliouine (A) | Données, features, ACP/LDA, modèles linéaires, ensemble par vote, GridSearch du Boosting, gestion du dépôt |
| Moulay Driss El Mehdi Chtioui (B) | SVM, Gradient Boosting, décision métier, exécution des entraînements |
| El Mezouari Abdelhadi (C) | Évaluation, arbre de décision, Random Forest, AdaBoost, clustering, ciblage des clients |

## Dataset
**Telco Customer Churn** (IBM), disponible sur Kaggle :
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Placer le fichier `WA_Fn-UseC_-Telco-Customer-Churn.csv` dans `data/raw/` (il n'est pas versionné).

## Structure
```
ML-Project/
├── data/raw/          # données brutes (non versionnées)
├── data/processed/    # données nettoyées (non versionnées)
├── notebooks/
│   ├── A_data_linear/
│   ├── B_runs/
│   └── C_eval_trees_clustering/
├── src/               # fonctions communes (pipeline, métriques)
├── models/            # modèles .joblib (non versionnés, partagés sur Google Drive)
└── reports/           # figures, rapport, slides
```

## Installation
```bash
git clone https://github.com/<compte>/ML-Project.git
cd ML-Project
python -m venv venv
# Windows : venv\Scripts\activate   |   Linux/Mac : source venv/bin/activate
pip install -r requirements.txt
```

## Règles Git
- `main` : version stable, aucun push direct.
- `dev` : branche d'intégration, on y fusionne par Pull Request.
- Branches de travail : `feature/data-prep` (Reda), `feature/svm` (Moulay Driss), `feature/eval-models` (Abdelhadi).
- Messages de commit : `feat:` ajout, `fix:` correction, `docs:` documentation.
- Faire `git pull origin dev` avant de commencer à travailler.
- Graine aléatoire commune : `random_state = 42`.

## Décisions de prétraitement
_À compléter au fur et à mesure._

## Lien vers les modèles entraînés
_Lien Google Drive à ajouter._
