# 🚢 Prédiction de survie sur le Titanic

Projet de **Machine Learning** en Python : prédire si un passager du Titanic a **survécu ou non**, à partir de ses informations (âge, sexe, classe du billet, etc.).

## 🎯 Objectif

- Nettoyer un jeu de données réel
- Entraîner et comparer **3 modèles** : KNN, Random Forest et XGBoost
- Évaluer les modèles avec **plusieurs métriques** (les classes sont déséquilibrées)
- Utiliser le meilleur modèle pour prédire la survie d'un nouveau passager

## 📁 Structure du projet

```
titanic-survival-prediction/
│
├── data/
│   └── titanic.csv                  # Données des 891 passagers (séparées par ;)
│
├── notebooks/
│   └── Titanic.ipynb                # Notebook : tout le projet, étape par étape
│
├── images/                          # Graphiques créés par le notebook
│   ├── 01_repartition_classes.png
│   ├── 02_matrice_knn.png
│   ├── 03_matrice_random_forest.png
│   ├── 04_matrice_xgboost.png
│   └── 05_comparaison_modeles.png
│
├── requirements.txt                 # Bibliothèques Python à installer
├── .gitignore                       # Fichiers ignorés par Git
└── README.md                        # Ce fichier
```

## 📊 Les données

Le fichier `data/titanic.csv` contient 891 passagers et 12 colonnes. La colonne à prédire est `Survived`.

| Colonne | Signification |
|---|---|
| `Survived` | 1 = a survécu, 0 = n'a pas survécu (**cible**) |
| `Pclass` | Classe du billet (1, 2 ou 3) |
| `Sex` | Sexe |
| `Age` | Âge |
| `SibSp` | Nombre de frères/sœurs/époux(se) à bord |
| `Parch` | Nombre de parents/enfants à bord |
| `Fare` | Prix du billet |
| `Embarked` | Port d'embarquement (C, Q ou S) |
| `PassengerId`, `Name`, `Ticket`, `Cabin` | Colonnes supprimées (inutiles ou trop de valeurs manquantes) |

### ⚠️ Classes déséquilibrées

Il y a **549 non-survivants (61,6 %)** contre **342 survivants (38,4 %)**. C'est pour cela que les modèles ne sont **pas jugés seulement sur l'accuracy** (voir la partie *Résultats*).

![Répartition des classes](images/01_repartition_classes.png)

## 🔧 Étapes du projet

1. **Chargement** des données avec `pandas`
2. **Nettoyage** :
   - suppression de `Cabin` (trop de valeurs manquantes)
   - `Age` manquant → remplacé par la **médiane**
   - `Embarked` manquant → remplacé par la **valeur la plus fréquente**
   - suppression de `PassengerId`, `Name` et `Ticket`
3. **Valeurs aberrantes** (`Age` et `Fare`) : détectées avec la méthode **IQR**, puis remplacées par la médiane
4. **Vérification des classes** : on compte les survivants et les non-survivants
5. **Préparation** :
   - encodage de `Sex` et `Embarked` en colonnes 0/1 (one-hot)
   - séparation **80 % entraînement / 20 % test**, avec `stratify` pour garder les mêmes proportions de survivants
   - normalisation des données (pour KNN)
6. **Modèles** (réglages choisis avec `GridSearchCV`, validation croisée et **F1-score**) :
   - **KNN** : cherche le meilleur nombre de voisins K
   - **Random Forest** : cherche le meilleur nombre d'arbres et la meilleure profondeur
   - **XGBoost** : réglages par défaut
7. **Évaluation** : accuracy, precision, recall, F1-score, matrices de confusion et graphique de comparaison
8. **Prédiction** sur un nouveau passager avec le meilleur modèle (choisi selon le F1-score)

## 🏆 Résultats

Comme les classes sont déséquilibrées, l'**accuracy seule peut tromper** : un modèle qui répondrait toujours « n'a pas survécu » aurait déjà environ 62 % de bonnes réponses. On compare donc les modèles avec plusieurs métriques, calculées pour la **classe 1 (survivants)**, la plus rare :

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| KNN (K = 3) | 0.782 | 0.727 | 0.696 | 0.711 |
| **Random Forest** | **0.810** | **0.807** | 0.667 | **0.730** |
| XGBoost | 0.788 | 0.718 | **0.739** | 0.729 |

![Comparaison des modèles](images/05_comparaison_modeles.png)

**Comment lire ce tableau :**
- **Precision** : parmi les passagers prédits « survivants », combien le sont vraiment
- **Recall** : parmi les vrais survivants, combien le modèle en trouve
- **F1-score** : moyenne entre precision et recall → **métrique utilisée pour choisir le meilleur modèle**

➡️ Le **Random Forest** a le meilleur F1-score (0.730), mais XGBoost est presque identique (0.729) et trouve **plus de vrais survivants** (recall 0.739). Les deux modèles sont donc très proches. Si on veut surtout ne pas rater de survivants, XGBoost est un bon choix.

### Matrices de confusion

| KNN | Random Forest | XGBoost |
|---|---|---|
| ![KNN](images/02_matrice_knn.png) | ![Random Forest](images/03_matrice_random_forest.png) | ![XGBoost](images/04_matrice_xgboost.png) |

**Exemple de prédiction :** un homme de 25 ans, en 3ᵉ classe, voyageant seul, avec un billet à 10, embarqué à Southampton → *le passager n'aurait pas survécu*.

## 🛠️ Technologies utilisées

- Python 3
- pandas
- matplotlib
- scikit-learn
- XGBoost
- Jupyter Notebook

## ▶️ Comment lancer le projet

1. **Télécharger** le projet :
   ```bash
   git clone https://github.com/MalakSaidani26/titanic-survival-prediction.git
   cd titanic-survival-prediction
   ```
2. **Installer** les bibliothèques :
   ```bash
   pip install -r requirements.txt
   ```
3. **Ouvrir** le notebook :
   ```bash
   jupyter notebook notebooks/Titanic.ipynb
   ```
4. Dans Jupyter, cliquer sur **Kernel → Restart & Run All** pour tout exécuter.

> ⚠️ Ne changez pas l'organisation des dossiers : le notebook lit les données dans `../data/` et enregistre les graphiques dans `../images/`.

## ⚠️ Limites et améliorations possibles

- Les valeurs aberrantes sont simplement remplacées par la médiane (méthode simple, pas toujours idéale).
- Les 3 modèles ont été testés avec une seule séparation train/test : l'écart entre Random Forest et XGBoost est trop petit pour conclure avec certitude.
- Idées pour améliorer : créer de nouvelles colonnes (taille de la famille, titre extrait du nom), tester d'autres modèles.

## 👩‍💻 Auteur

**Malak Saidani** — [GitHub](https://github.com/MalakSaidani26)
