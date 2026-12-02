# TP — Dépistage du diabète : Classification et Déploiement Streamlit / contenu généré par IA
Cours : 420-1AA-TT — Apprentissage automatique et intelligence artificielle

======================================================================
1. INSTALLATION ET LANCEMENT
======================================================================

# 1. Créer et activer l'environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Exécuter le notebook d'entraînement (génère le dossier models/)
jupyter notebook entrainement_modeles.ipynb

# 4. Lancer l'application web Streamlit
streamlit run app.py


======================================================================
2. RÉSULTATS : TOP 5 DES MODÈLES PAR CRITÈRE (ENSEMBLE DE TEST)
======================================================================

Classement selon l'Accuracy :
- #1. AdaBoost : Accuracy = 77,92 % | Recall = 64,81 %
- #2. Random Forest : Accuracy = 75,97 % | Recall = 59,26 %
- #3. Hist Gradient Boosting : Accuracy = 75,97 % | Recall = 59,26 %
- #4. Gradient Boosting : Accuracy = 75,32 % | Recall = 59,26 %
- #5. Bagging : Accuracy = 75,32 % | Recall = 51,85 %

Classement selon le Recall :
- #1. AdaBoost : Recall = 64,81 % | Accuracy = 77,92 %
- #2. Gaussian Naive Bayes : Recall = 64,81 % | Accuracy = 70,78 %
- #3. Random Forest : Recall = 59,26 % | Accuracy = 75,97 %
- #4. Hist Gradient Boosting : Recall = 59,26 % | Accuracy = 75,97 %
- #5. Gradient Boosting : Recall = 59,26 % | Accuracy = 75,32 %


======================================================================
3. ANALYSE DES CLASSEMENTS ET RECOMMANDATION POUR LE DÉPISTAGE
======================================================================

Les deux classements diffèrent en raison du déséquilibre des classes dans le jeu de données (65,1 % de patientes non diabétiques contre 34,9 % de diabétiques)[cite: 19, 21]. Un modèle conservateur qui prédit souvent la classe majoritaire (non diabétique) obtient mécaniquement une bonne Accuracy globale (ex. Bagging avec 75,32 % d'Accuracy, mais seulement 51,85 % de Recall), tandis qu'un modèle plus sensible aux cas positifs comme Gaussian Naive Bayes atteint un Recall élevé (64,81 %) au prix d'un peu plus de fausses alertes (Accuracy de 70,78 %)[cite: 25].

Critère recommandé : Pour un outil de dépistage médical, il faut privilégier le Recall (et choisir ici AdaBoost, premier sur les deux critères avec 64,81 % de Recall et 77,92 % d'Accuracy)[cite: 1, 25]. Dans un contexte clinique, rater un patient réellement diabétique (faux négatif) entraîne un retard de prise en charge grave, alors qu'une fausse alerte (faux positif) sera simplement levée par un examen médical complémentaire[cite: 1].


======================================================================
4. EXTENSIONS INTÉGRÉES DANS L'APPLICATION (app.py)
======================================================================

- Patients types : Liste déroulante permettant de préremplir rapidement le formulaire avec trois profils cliniques prédéfinis (risque faible, risque moyen, risque élevé)[cite: 4].
- Validation médicale : Affichage automatique d'un avertissement si Glucose, BloodPressure ou BMI vaut 0, valeur physiologiquement impossible pour un patient vivant[cite: 4].
- Comparaison multi-modèles : Bouton permettant d'appliquer simultanément les 10 modèles sauvegardés au même patient et de visualiser leurs probabilités sous forme de graphique en barres horizontales et de tableau récapitulatif[cite: 4].
