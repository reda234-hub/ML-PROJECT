# Rapport - SVM, Gradient Boosting et décision métier (Moulay Driss El Mehdi Chtioui)

## 1. Protocole

- Mêmes données que l'équipe : 5 634 clients en train, 1 409 en test, `random_state = 42`.
- Réglages choisis par validation croisée stratifiée à 5 folds, avec la ROC AUC.
- Standardisation du SVM apprise dans chaque fold, à l'intérieur du pipeline.
- Le modèle final et le seuil sont choisis sur le train. Le test sert seulement à mesurer.

## 2. SVM

Déséquilibre géré avec `class_weight="balanced"`. Une grille a été testée par noyau.

| Noyau | Meilleurs réglages | AUC train | AUC validation | AUC test |
|---|---|---|---|---|
| **Linéaire** | C = 0,01 | 0,845 | 0,843 ± 0,010 | 0,836 |
| RBF | C = 10, gamma = 0,001 | 0,849 | 0,843 ± 0,010 | 0,835 |
| Polynomial | C = 10, gamma = 0,001, degré 2 | 0,849 | 0,843 ± 0,010 | 0,836 |

Les trois noyaux sont à égalité, et ils classent les clients du test de la même façon au seuil par défaut (précision 0,458, rappel 0,821). On retient le **noyau linéaire**, le plus simple. Une frontière non linéaire n'apporte rien ici.

## 3. Gradient Boosting

| Modèle | Réglages | AUC train | AUC validation | AUC test |
|---|---|---|---|---|
| Base | 100 arbres, profondeur 3, taux 0,1 | 0,871 | 0,849 ± 0,011 | 0,847 |
| Optimisé (grille de Reda) | 200 arbres, profondeur 1, taux 0,2 | 0,857 | 0,851 ± 0,012 | 0,849 |

Le GridSearch améliore peu l'AUC, mais réduit l'écart entre train et validation de 0,023 à 0,005.

## 4. Biais et variance

| Modèle | AUC train | AUC validation | Écart | Diagnostic |
|---|---|---|---|---|
| SVM linéaire (C = 0,01) | 0,845 | 0,843 | 0,002 | Variance très faible |
| SVM RBF (gamma = 1) | 0,928 | 0,740 | 0,188 | Variance élevée |
| Gradient Boosting (10 arbres, profondeur 1) | 0,821 | 0,817 | 0,004 | Biais élevé |
| Gradient Boosting (base) | 0,871 | 0,849 | 0,023 | Sur-apprentissage modéré |
| Gradient Boosting (400 arbres, profondeur 6) | 0,990 | 0,801 | 0,189 | Variance élevée |

Les modèles simples sont les meilleurs. Pour le SVM linéaire, la validation ne progresse presque plus au-delà d'environ 1 100 clients : ajouter des clients n'aiderait probablement pas.

Figures : `B02_svm_biais_variance`, `B03_gb_biais_variance`.

## 5. Validation croisée finale

| Modèle | AUC validation | Écart-type | Écart train - validation | AUC test |
|---|---|---|---|---|
| **Gradient Boosting (optimisé)** | **0,851** | 0,012 | 0,005 | 0,849 |
| AdaBoost (optimisé) | 0,850 | 0,012 | 0,010 | 0,848 |
| Soft voting | 0,850 | 0,012 | 0,010 | 0,846 |
| AdaBoost (stumps) | 0,849 | 0,012 | 0,007 | 0,843 |
| Gradient Boosting (base) | 0,849 | 0,011 | 0,023 | 0,847 |
| Random Forest | 0,847 | 0,012 | 0,022 | 0,845 |
| Régression logistique | 0,845 | 0,012 | 0,002 | 0,840 |
| SVM (polynomial) | 0,843 | 0,010 | 0,005 | 0,836 |
| SVM (RBF) | 0,843 | 0,010 | 0,005 | 0,835 |
| SVM (linéaire) | 0,843 | 0,010 | 0,002 | 0,836 |
| Arbre de décision (élagué) | 0,833 | 0,009 | 0,019 | 0,830 |
| Naïve Bayes | 0,833 | 0,011 | 0,001 | 0,823 |
| k-NN (SMOTE) | 0,831 | 0,011 | 0,010 | 0,827 |

**Modèle final : Gradient Boosting optimisé.** Il a la meilleure AUC de validation et sur-apprend très peu. Son avance sur les modèles suivants est toutefois minime, environ 0,001. La régression logistique reste une alternative crédible si l'on préfère un modèle plus facile à expliquer.

Figure : `B04_cv_finale`.

## 6. Décision métier : le seuil

Rater un client qui part coûte plus cher que proposer une offre pour rien. Le seuil 0,5 n'est donc pas adapté.

**Hypothèses** (le jeu de données ne contient pas de coûts) :
- Client perdu : 12 mois de facture, soit 898 $. La facture moyenne des clients partis est de 74,86 $.
- Offre : 1 mois de facture, soit 75 $.
- Succès de l'offre : 30 % des clients sur le départ restent.

Le seuil qui minimise le coût sur les prédictions out-of-fold du train est **0,25**, proche du seuil théorique (0,278). Résultats sur le test :

| Stratégie | Clients contactés | Départs repérés (sur 374) | Précision | Rappel | Gain estimé |
|---|---|---|---|---|---|
| Seuil 0,5 | 292 | 199 | 0,682 | 0,532 | 31 800 $ |
| **Seuil 0,25** | 614 | 302 | 0,492 | 0,807 | **35 400 $** |
| Contacter tout le monde | 1 409 | 374 | 0,265 | 1,000 | -4 700 $ |

Le gain est calculé par rapport à l'absence d'action. Le seuil 0,25 atteint aussi l'objectif de rappel d'au moins 0,75 fixé au début du projet.

**Budget limité :** en contactant seulement les 20 % de clients les plus risqués, on touche 52 % des départs du test, soit 2,6 fois mieux qu'au hasard. 91 % de cette liste appartient au segment « fibre récente, contrat mensuel » d'Abdelhadi.

**Limite principale :** le seuil optimal varie de 0,10 à 0,78 selon le prix et l'efficacité de l'offre. L'entreprise devrait mesurer ces deux valeurs avec une campagne pilote avant de fixer le seuil.

Figure : `B05_seuil_cout`.
