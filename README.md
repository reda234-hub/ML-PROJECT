# ML Project — Prédiction et segmentation du churn client

Projet du cours **Machine Learning Techniques**, réalisé en trinôme.

## Équipe
| Membre | Rôle |
|---|---|
| Reda Tizliouine | Données, features, ACP/LDA, modèles linéaires, ensemble par vote, GridSearch du Boosting, gestion du dépôt |
| Moulay Driss El Mehdi Chtioui | SVM, Gradient Boosting, décision métier, exécution des entraînements |
| El Mezouari Abdelhadi | Évaluation, arbre de décision, Random Forest, AdaBoost, clustering, ciblage des clients |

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
- `TotalCharges` : 11 valeurs vides (clients avec `tenure = 0`) remplacées par 0.
- `customerID` supprimé, `Churn` converti en 0/1, « No internet service » et « No phone service » remplacés par « No ».
- Aucun outlier selon la méthode IQR : aucune ligne supprimée.
- Encodage one-hot avec `drop_first=True` ; séparation 80/20 stratifiée, `random_state = 42`.
- `StandardScaler` appris sur le train uniquement.
- 15 variables gardées sur 23 (corrélation, VIF, LASSO). Sélection forward/backward et création de variables testées, sans gain.
- Déséquilibre : `class_weight="balanced"` ou SMOTE **dans un pipeline**. Ne pas faire de validation croisée sur `X_train_smote.csv`.

## Ordre d'exécution
1. `A_data_linear/` : `01_eda`, `02_cleaning`, `03_features` (crée les fichiers de `data/processed/`), `04_linear_knn_nb`
2. `B_runs/` : `01_boosting_gridsearch` avec `SAMPLE_FRAC = 1.0` (crée `reports/best_params_boosting.json`), `02_svm`, `03_gradient_boosting`
3. `A_data_linear/05_voting` (utilise les réglages du boosting)
4. `C_eval_trees_clustering/` : `03` à `06` (la comparaison finale lit tous les `reports/results_*.csv`)
5. `B_runs/` : `04_final_cv` (validation croisée de tous les modèles), puis `05_seuil_decision`

## Lien vers les modèles entraînés
[Dossier Google Drive des modèles (.joblib)](https://drive.google.com/drive/folders/12gRTFnbsLXPTWeyAZkPse-Bd-aJLzF0B) : à placer dans `models/`.
