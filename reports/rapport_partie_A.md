# Rapport - Partie A (Reda Tizliouine)

## 1. Compréhension du besoin (business understanding)

**Problème.** Un opérateur télécom perd des clients : 26,5 % des 7 043 clients du jeu de données ont résilié. Conquérir un nouveau client coûte en général plus cher que garder un client existant. L'entreprise veut donc repérer les clients à risque avant leur départ.

**Objectifs.**
- Prédire, pour chaque client, le risque de départ (classification binaire).
- Comprendre les facteurs associés au départ, pour choisir des actions de fidélisation.
- Classer les clients par risque, pour contacter les plus urgents en premier.

**Contraintes.**
- Classes déséquilibrées (73,5 % / 26,5 %) : un modèle qui prédit toujours « reste » a 73,5 % d'accuracy et ne sert à rien.
- Les deux erreurs n'ont pas le même coût. Rater un client qui part fait perdre ses revenus futurs ; contacter un client fidèle coûte seulement une offre ou un appel.
- Le modèle doit être explicable à une équipe marketing.
- Les données sont une photo à un moment donné : elles montrent des associations, pas des causes.

**Critères de succès.**
- ROC AUC nettement supérieure à 0,5 (hasard), pour bien classer les clients.
- Rappel élevé (au moins 0,75), avec une précision nettement supérieure à 26,5 %, celle d'un ciblage au hasard.
- Scores proches entre train et validation (pas de sur-apprentissage).

## 2. Analyse exploratoire

- **Ancienneté :** les clients qui partent sont surtout récents. C'est la variable numérique la plus liée au churn (corrélation d'environ -0,35).
- **Internet :** 41,9 % de churn avec la fibre, 19,0 % avec le DSL, 7,4 % sans internet.
- **Sécurité en ligne :** 41,8 % de churn sans ce service, 14,6 % avec.
- **Profil à risque :** contrat mensuel, fibre, paiement par chèque électronique, sans support technique ni sécurité en ligne.
- **Sans effet :** le genre (26,9 % contre 26,2 %).

Figures : `eda_01` à `eda_05`.

## 3. Nettoyage

| Problème | Décision |
|---|---|
| 11 valeurs vides dans `TotalCharges` (clients avec `tenure = 0`) | Remplacées par 0 : ces clients n'ont encore rien payé |
| `customerID` | Supprimé : simple identifiant |
| « No internet service », « No phone service » | Remplacés par « No » : information déjà dans `InternetService` et `PhoneService` |
| Doublons | Aucun `customerID` en double |
| Outliers (méthode IQR) | Aucun sur les 3 variables continues |

## 4. Préparation des variables

- **Encodage** one-hot : 19 variables deviennent 23.
- **Séparation** 80/20 stratifiée : 5 634 clients en train, 1 409 en test.
- **Standardisation** apprise sur le train uniquement, pour éviter toute fuite de données.

**Sélection.** `TotalCharges` est corrélée à `tenure` (0,83) et a été retirée. Le VIF a révélé un problème invisible dans l'EDA : `MonthlyCharges` a un VIF d'environ 860, car le prix est presque la somme des services souscrits. LASSO l'a retirée. Il reste **15 variables**, avec un VIF maximal de 2,6.

| Variables | Régression logistique (AUC) | Gradient Boosting (AUC) |
|---|---|---|
| 23 variables | 0,846 | 0,847 |
| 15 variables | 0,845 | 0,849 |

La sélection forward retrouve 14 de ces 15 variables. Les variables créées (nombre de services, nouveau client, fibre sans sécurité) n'apportent pas de gain et n'ont pas été gardées.

**ACP et LDA.** L'ACP a besoin de 15 composantes pour 90 % de la variance. Avec une seule composante, la LDA atteint une AUC de 0,841, contre 0,553 pour l'ACP : la direction où les clients varient le plus n'est pas celle qui sépare les classes.

Figures : `feat_01_lasso`, `feat_02_pca`, `feat_03_lda`.

## 5. Régression logistique, k-NN et Naïve Bayes

Réglages choisis par validation croisée à 5 folds. Résultats sur le test :

| Modèle | Précision | Rappel | F1 | ROC AUC |
|---|---|---|---|---|
| Régression logistique (équilibrée) | 0,508 | 0,770 | 0,612 | 0,840 |
| k-NN (k = 101, SMOTE) | 0,459 | 0,842 | 0,594 | 0,827 |
| Naïve Bayes | 0,494 | 0,765 | 0,600 | 0,823 |

- **Déséquilibre :** `class_weight="balanced"` fait passer le rappel de la régression logistique de 0,54 à 0,80 en validation croisée, sans changer l'AUC.
- **Interprétation :** l'ancienneté et le contrat de deux ans sont les plus associés à la fidélité ; la fibre et le chèque électronique, au départ.

**Biais et variance** (AUC en validation croisée) :

| Modèle | Train | Validation | Écart |
|---|---|---|---|
| Régression logistique | 0,847 | 0,845 | 0,002 |
| k-NN (k = 101, SMOTE) | 0,842 | 0,831 | 0,010 |
| Naïve Bayes | 0,833 | 0,833 | 0,001 |
| k-NN (k = 1) | 0,932 | 0,658 | 0,274 |

Le k-NN avec k = 1 apprend par cœur (variance élevée). Les trois modèles retenus ne sur-apprennent pas ; leur limite vient plutôt du biais.

Figures : `lin_01` à `lin_04`.

## 6. Ensemble par vote

> **Provisoire :** à mettre à jour après le GridSearch final du boosting.

Le vote combine AdaBoost, Gradient Boosting et Random Forest, les trois meilleurs en validation croisée. Résultats sur le test :

| Modèle | Précision | Rappel | F1 | ROC AUC |
|---|---|---|---|---|
| AdaBoost | 0,511 | 0,781 | 0,618 | 0,845 |
| Gradient Boosting | 0,534 | 0,738 | 0,620 | 0,843 |
| Random Forest | 0,512 | 0,802 | 0,625 | 0,842 |
| Hard voting | 0,516 | 0,781 | 0,621 | - |
| **Soft voting** | 0,527 | 0,773 | **0,627** | 0,844 |

Le gain est minime : les modèles classent les clients presque de la même façon (corrélation d'environ 0,98), donc leurs erreurs ne se compensent pas. La performance plafonne autour de 0,84-0,85 d'AUC pour tous les bons modèles. La limite semble venir des données disponibles, pas du choix du modèle.

Figure : `vote_01_resultats`.
