# Projet : Terminal Quest, un RPG textuel

Un petit jeu de rôle en mode texte. On part du village de Mouillebœuf-sur-Flaque avec un héros
aux statistiques ridicules (Gérard, barde asthmatique ; Brenda, paladine myope ; Kévin, mage
stagiaire ; Josiane, voleuse retraitée), on explore une carte de 9 zones en faisant des choix, on
meurt, et on dépense les âmes gagnées pour améliorer le héros avant de repartir.

![Écran titre](captures/ecran_titre.png)

Le jeu sert de prétexte : chaque mécanique repose sur une notion du module.

| Mécanique | Notion du cours | Fichier |
|---|---|---|
| Noms des mobs générés, rareté = perplexité du nom | n-grammes de caractères, lissage, perplexité, entropie | `langue.py`, `corpus.py` |
| Dialogues des PNJ, mélange d'un style épique et d'une notice de montage | bigrammes de mots, interpolation de deux modèles | `langue.py` |
| Patrouilles de mobs, danger de chaque zone, trésor caché | matrice de transition, distribution stationnaire, méthode de la puissance | `carte.py` |
| Placement du boss et du marchand, la carte change avec les choix | PageRank | `carte.py` |
| Comportement des mobs (Frapper, Charger, Insulter, Dormir) | chaîne de Markov paramétrée par un softmax | `mobs.py` |
| Les mobs s'adaptent au style du joueur | descente de gradient, dérivation automatique à travers la méthode de la puissance | `mobs.py`, `autodiff.py` |
| Le Directeur règle la difficulté | descente de gradient (projetée sur une région de confiance), conditionnement, saturation de la sigmoïde | `directeur.py` |
| Bestiaire : la « personnalité commune » des mobs | SVD, approximation de rang 1, Eckart-Young | `rang_faible.py` |
| Styles de jeu des héros (« le Bourrin », « le Fuyard »…) | SVD d'une matrice centrée, axes principaux | `rang_faible.py` |
| « GPS » du héros perdu : nombre moyen de pas jusqu'au boss | méthodes itératives (Jacobi, Gauss-Seidel), conditionnement | `carte.py` |

L'étude mathématique de chaque mécanique (courbes, comparaisons, effet des paramètres, erreurs
rencontrées et corrigées) est dans **`analyse.ipynb`**.

## Principaux résultats du carnet

- **Méthodes itératives** (§ 7) : pour le « GPS » du héros perdu, Gauss-Seidel converge en
  80 itérations contre 152 pour Jacobi, car son rayon spectral est le carré de celui de Jacobi.
  Quand le repaire du boss devient presque inaccessible, le conditionnement monte jusqu'à
  7 714 et Jacobi passe de 152 à 85 687 itérations.
- **SVD** (§ 6) : sur les parties de trois bots aux profils connus, 2 axes suffisent pour
  retrouver le profil dans 86 % des cas, autant qu'avec les 9 dimensions (85 %). Pour les
  mobs, l'approximation de rang 1 garde 89 % de l'énergie.
- **Dérivation automatique** (§ 4) : le gradient des nombres duaux coïncide avec les
  différences finies à 1e-10 près.
- **Quatre défauts trouvés en jouant, puis corrigés** : noms de mobs illisibles (§ 1), mobs
  figés sur une seule action (§ 4), Directeur bloqué par la saturation de la sigmoïde (§ 5.2),
  Directeur qui extrapolait après deux combats (§ 5.3). Pour ce dernier, la région de
  confiance fait passer de 16 parties sur 20 à 0 celles où la difficulté dépasse 4 dès le
  début, et les morts sur les 10 premiers combats de 0,45 à 0,05 par partie.

## Jouer

Depuis la racine du dépôt, une fois l'environnement installé (Python 3.12, voir le README à la racine) :

Windows (PowerShell) :

```powershell
cd projet
..\.venv\Scripts\python jeu.py
```

Linux / macOS :

```bash
cd projet
../.venv/bin/python jeu.py
```

(Si numpy est déjà installé, `python jeu.py` ou `python3 jeu.py` suffit.)

On répond aux menus en tapant le numéro de son choix, puis Entrée. Au premier lancement, le
menu « Comment jouer » explique les règles : le but, les stats, l'effet de chaque action de
combat. En combat, chaque action affiche son effet chiffré, et le jeu indique ce que le mob
joue le plus souvent après son dernier coup (sa chaîne de Markov). La sauvegarde (`sauvegarde.json`) est
partagée : à plusieurs, on se passe le clavier. Chaque expédition améliore son propre héros, et
apprend aux mobs comment jouent **tous** les joueurs. Après quelques expéditions, le menu
« Styles de jeu des héros (SVD) » dit qui joue comment, et « Regarder la carte » donne, pour
chaque zone, le temps moyen avant de tomber sur le boss si l'on se perd.

**Un combat** : chaque action affiche son effet chiffré, et le jeu prévient de ce que le mob joue
le plus souvent après son dernier coup.

![Un combat](captures/combat.png)

**La carte** : les routes entre zones, le danger (distribution stationnaire), l'importance
(PageRank) et le temps moyen avant de tomber sur le boss si l'on se perd (Gauss-Seidel).

![La carte](captures/carte.png)

Pour regarder un bot jouer 20 expéditions, avec à la fin le bestiaire, l'état du Directeur et
l'analyse des styles :

```powershell
..\.venv\Scripts\python jeu.py --auto 20 --profil prudent --graine 1
```

```bash
../.venv/bin/python jeu.py --auto 20 --profil prudent --graine 1
```

Les profils sont `bourrin`, `prudent` et `peureux`. Ajouter `--verbeux` affiche toute la partie.
Le mode automatique écrit dans `sauvegarde_simulation.json` et ne touche pas à la vraie sauvegarde.

## Organisation

```
projet/
├── jeu.py          boucle de jeu, menus, sauvegarde, bot
├── carte.py        zones, routes, patrouilles, PageRank, événements, Jacobi et Gauss-Seidel
├── mobs.py         combat, matrice des gains, apprentissage des mobs
├── directeur.py    difficulté adaptative
├── rang_faible.py  SVD : styles de jeu, personnalité commune des mobs
├── langue.py       modèles de langue (noms, dialogues)
├── corpus.py       corpus d'entraînement, écrits pour le projet (+ noms de fromages)
├── autodiff.py     nombres duaux à n directions (gradient en une seule évaluation)
├── analyse.ipynb   étude de chaque mécanique
└── captures/       captures d'écran du jeu
```

Seuls numpy et, pour le carnet, matplotlib et networkx sont utilisés. La dérivation automatique
est écrite à la main : elle est vérifiée contre des différences finies dans le carnet (écart de
l'ordre de 1e-10).
