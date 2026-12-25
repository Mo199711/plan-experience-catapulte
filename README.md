# Plan d'expérience : réglage d'une catapulte

![tests](https://github.com/Mo199711/plan-experience-catapulte/actions/workflows/tests.yml/badge.svg)

Quels réglages font varier la portée d'une catapulte, lesquels interagissent, et comment viser une distance précise ? Ce projet analyse un **plan factoriel complet 2³ répété** (16 tirs) réalisé sur une catapulte de démonstration, puis utilise le modèle obtenu pour atteindre une cible de 292 cm.

> Projet réalisé en équipe dans le cadre du Master Ingénierie et Science des Données (ISM-AG), Université Toulouse Jean-Jaurès, module *Science des données et intelligence artificielle avancées*. Les mesures viennent des essais faits en séance ; l'analyse d'origine avait été menée avec le logiciel JMP. Elle est ici reprogrammée en Python, vérifiée et complétée.

## Le problème

La catapulte a cinq réglages. Deux ont été fixés (ancrage de la coupelle, butée) et trois ont été étudiés à deux niveaux :

| Facteur | Code | Niveau haut (+1) | Niveau bas (−1) |
|---|---|---|---|
| Point d'attache de l'élastique | E | A (position la plus haute) | B (deux crans plus bas) |
| Point pivot | P | 1 (position la plus haute) | 2 (deux crans plus bas) |
| Angle de départ | T | 184° (en butée) | 160° |

La réponse est la distance entre le socle et le point d'impact (marqué sur du papier aluminium). Le budget était de 16 tirs : les 8 combinaisons, chacune tirée deux fois de suite (répétition). Les données sont dans [`data/essais.csv`](data/essais.csv) et les 4 tirs de confirmation dans [`data/confirmation.csv`](data/confirmation.csv).

Objectifs : classer les facteurs par importance (diagramme de Pareto), modéliser la portée, puis régler la catapulte pour atteindre **292 cm**.

## Méthode

* **Régression sur facteurs codés** (−1 / +1) par moindres carrés, écrite avec numpy ([`src/doe.py`](src/doe.py)). Dans un plan 2³ orthogonal, chaque effet est la différence entre la moyenne des tirs au niveau haut et au niveau bas.
* **Modèle complet** (3 effets principaux et 4 interactions) : son résidu est exactement l'erreur pure, c'est à dire l'écart entre les deux tirs d'un même réglage (8 degrés de liberté). Il sert au diagramme de Pareto.
* **Modèle réduit** (5 termes : E, P, T, E×T, P×T), celui retenu dans la version du cours, avec ANOVA et test de défaut d'ajustement.
* **Réglage pour la cible** : à élastique A et pivot 1, le modèle est linéaire en angle ; on résout pour 292 cm et on calcule l'intervalle de prédiction à 95 % de la moyenne de 4 tirs, comparé aux tirs de confirmation.

## Résultats

![Analyse](results/analyse_catapulte.png)

### Importance des facteurs

| Terme | Effet (cm) | t | p |
|---|---:|---:|---:|
| Point pivot | +97,8 | 37,9 | < 0,0001 |
| Angle de départ | +94,6 | 36,6 | < 0,0001 |
| Attache élastique | +50,8 | 19,7 | < 0,0001 |
| Pivot × angle | +32,8 | 12,7 | < 0,0001 |
| Élastique × angle | +12,8 | 5,0 | 0,001 |
| Élastique × pivot × angle | +7,6 | 2,9 | 0,019 |
| Élastique × pivot | +0,1 | 0,02 | 0,98 |

*Modèle complet, erreur pure à 8 degrés de liberté (écart type de répétition : 5,2 cm).*

* **Le pivot et l'angle dominent à égalité** (près de 1 m d'écart chacun entre les deux niveaux), l'élastique vient loin derrière avec la moitié de cet effet. L'équipe avait pronostiqué un angle seul dominant ; c'est le pronostic « angle et pivot au même niveau, devant l'élastique » qui se vérifie.
* **Les réglages ne s'additionnent pas** : passer de 160° à 184° fait gagner 127 cm avec le pivot en position haute, mais seulement 62 cm en position basse. L'angle amplifie aussi l'effet de l'élastique. En revanche élastique et pivot n'interagissent pas entre eux.
* **Modèle réduit** : R² = 0,995 (ajusté 0,993), écart type résiduel 6,7 cm, ANOVA F = 403,8. L'analyse de la variance, les sommes de carrés et les logworth publiés dans la version du cours sont retrouvés à l'identique (vérifié par les tests).

### Atteindre 292 cm

| Modèle | Réglage | Prédiction | IP 95 % de la moyenne de 4 tirs |
|---|---|---:|---:|
| Réduit (5 termes) | A, pivot 1, angle **178,7°** | 292,0 cm | 281,6 à 302,4 cm |
| Complet (7 termes) | A, pivot 1, angle 178,4° | 292,0 cm | 283,0 à 301,0 cm |

Les 4 tirs de confirmation (279, 279, 287, 292 cm) ont une moyenne de **284,3 cm**, soit 7,8 cm (2,7 %) sous la cible. Cette moyenne reste dans l'intervalle de prédiction des deux modèles, et l'écart à 292 cm n'est pas significatif (test de Student, p = 0,094). Le modèle est donc validé, avec une dispersion tir à tir (écart type 6,4 cm) du même ordre que celle des essais.

Tableaux complets : [`results/`](results/).

## Améliorations par rapport à la version du cours

* **Le diagramme de Pareto demandé par le sujet est produit** : le compte rendu d'origine ne donnait qu'un tableau de logworth du modèle réduit.
* **Un choix de modèle discuté** : le modèle réduit écarte l'interaction triple, alors que le modèle complet la juge significative (p = 0,019) et que le test de défaut d'ajustement est limite (p = 0,054). Les deux modèles sont présentés ; ils donnent le même angle à 0,3° près, donc ce choix ne change pas la décision.
* **Les tirs de confirmation sont exploités** : ils étaient simplement listés. Ils sont ici comparés à un intervalle de prédiction et testés contre la cible.
* **Des limites de protocole signalées** :
  * les deux tirs d'un réglage sont des *répétitions* (sans démonter le réglage), pas des réplications : l'erreur pure sous estime probablement la variabilité réelle, ce qui rend optimiste la significativité des petits effets (élastique × angle, interaction triple) ;
  * les essais ont été faits dans l'ordre standard, sans randomisation, et l'angle n'a changé qu'une fois (tirs 1 à 8 puis 9 à 16) : une usure de l'élastique serait confondue avec l'effet de l'angle. On ne voit pas de dérive entre le premier et le second tir d'un réglage (−2,2 cm en moyenne, p = 0,43), mais une dérive entre les deux blocs ne peut pas être exclue ;
  * le réglage à 178,7° suppose que la portée varie linéairement avec l'angle entre 160° et 184°. Sans point au centre, cette hypothèse n'est pas testable ; un plan avec points centraux la vérifierait ;
  * l'angle utilisé pour les tirs de confirmation n'était pas noté : la comparaison suppose le réglage prédit par le modèle.
* **Un code ouvert et vérifié** : l'analyse JMP est remplacée par du Python, avec des tests qui retrouvent les chiffres d'origine, et une intégration continue.

## Lancer le projet

```bash
pip install -r requirements.txt
python main.py      # ajuste les modèles et écrit tableaux et figure dans results/
pytest -q           # vérifie le plan, les calculs et la reproduction des chiffres d'origine
```

## Structure

```
data/essais.csv             16 tirs du plan factoriel 2³ répété
data/confirmation.csv       4 tirs de confirmation pour la cible de 292 cm
src/doe.py                  codage des facteurs, régression, ANOVA, erreur pure, prédiction
main.py                     analyses, tableaux et figure
tests/test_doe.py           tests pytest
results/                    tableaux CSV et figure
```

## Outils

Python, numpy, pandas, scipy, matplotlib, pytest, GitHub Actions.

## Auteur

Mondir Ibrahimi, Data Scientist. [GitHub](https://github.com/Mo199711)
