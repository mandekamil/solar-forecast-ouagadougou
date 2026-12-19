# Prévision de l'irradiation solaire à Ouagadougou par machine learning

**Question :** peut-on prévoir l'irradiation solaire de demain à partir de la météo d'aujourd'hui,
et de combien un modèle de machine learning fait-il mieux que des méthodes simples ?

**Pourquoi c'est utile :** pour une centrale solaire ou un système hybride (solaire + réseau/groupe),
savoir à l'avance combien le soleil va produire permet de planifier le stockage, la charge et l'usage du groupe électrogène.

## Données
[NASA POWER](https://power.larc.nasa.gov/), données journalières pour Ouagadougou (12,37 °N, 1,52 °O), 2015-2025 :
- `GHI` : irradiation globale horizontale (kWh/m²/jour), c'est la variable à prévoir
- `TEMP` (°C), `HUMID` (%), `VENT` (m/s), `PLUIE` (mm/jour)

## Méthode
1. Téléchargement et nettoyage (valeurs manquantes = -999).
2. Création de variables : GHI des jours précédents, moyennes glissantes, météo du jour, pluie cumulée, saison.
3. Découpage **chronologique** : entraînement sur 2015-2022, test sur 2023-2025 (on teste sur le futur, comme en réalité).
4. Comparaison de 5 approches :
   - *Persistance* : demain = aujourd'hui
   - *Climatologie* : moyenne historique du même jour de l'année
   - *Régression Ridge*, *Random Forest*, *Gradient Boosting*
5. Traduction en énergie : installation PV fictive de 5 kWc (PR = 0,75), E = GHI x Pc x PR.

## Lancer le projet
```bash
pip install -r requirements.txt
python solar_forecast.py              # données réelles NASA (connexion internet requise la 1re fois)
python solar_forecast.py --synthetic  # test hors-ligne avec données fictives (résultats sans valeur)
```
Les graphiques et le tableau de résultats sont créés dans `results/`.

## Résultats
## Résultats

Test sur 2023-2025 (1 096 jours jamais vus pendant l'entraînement). Entraînement sur 2015-2022 (2 892 jours).
Variable prévue : irradiation globale horizontale de demain, en kWh/m²/jour.

| Modèle | MAE | RMSE | R² | Gain MAE vs persistance |
|---|---|---|---|---|
| Persistance (demain = aujourd'hui) | 0,813 | 1,226 | -0,498 | référence |
| Climatologie (moyenne du jour) | 0,688 | 0,932 | 0,135 | 15,3 % |
| Régression Ridge | 0,671 | 0,927 | 0,145 | 17,5 % |
| **Random Forest** | **0,652** | **0,902** | **0,191** | **19,8 %** |
| Gradient Boosting | 0,682 | 0,951 | 0,100 | 16,1 % |

MAE = erreur absolue moyenne (plus bas = mieux). RMSE pénalise davantage les grosses erreurs.

![Comparaison des modèles](results/comparaison_modeles.png)

### Ce qu'on observe
- **Le Random Forest est le meilleur modèle** : son erreur est inférieure de 19,8 % à celle de la persistance
  et d'environ 5 % à celle de la climatologie (0,652 contre 0,688).
- **Le gain face à la climatologie est modeste.** L'essentiel de la prévision vient déjà de la saison
  (saison sèche très ensoleillée, saison des pluies plus nuageuse). Le machine learning n'ajoute qu'une amélioration
  limitée sur la variabilité d'un jour à l'autre.
- **Le R² du meilleur modèle est faible (0,19)** : prévoir les nuages de demain à partir de la seule météo d'aujourd'hui est difficile.
  Le modèle suit bien la tendance mais manque les chutes brutales d'irradiation
  (par exemple début septembre et mi-décembre 2025, voir le graphique ci-dessous).
- **La persistance est la moins bonne méthode** (R² négatif) : l'irradiation d'un jour à l'autre peut changer fortement.

![Prévu contre réel](results/prevu_vs_reel.png)

### Variables les plus utiles (Random Forest)
L'irradiation du jour, sa moyenne sur 7 jours, la saison, puis la pluie récente (jour et cumul sur 7 jours).

![Importance des variables](results/importance_variables.png)

### Traduction en énergie
Pour une installation fictive de 5 kWc (performance ratio 0,75), la production moyenne est de 21,8 kWh/jour.
L'erreur de prévision du Random Forest est de 2,44 kWh/jour, soit **11,2 %** de la production moyenne.

## Limites (à connaître et à mentionner)
- Le GHI est mesuré sur un plan horizontal ; un vrai système a des panneaux inclinés (PVSyst fait ce calcul).
- Les données NASA POWER sont issues de satellites et de modèles, pas de mesures au sol : elles ont des erreurs.
- La prévision est à J+1 seulement, avec peu de variables. Des images satellites ou des prévisions météo officielles amélioreraient le résultat.

## Pistes d'amélioration
Prévision à plusieurs jours, ajout d'autres stations (Bobo-Dioulasso), réglage des hyperparamètres,
prévision de la consommation d'un site, détection d'anomalies de production.
