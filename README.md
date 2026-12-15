# Modélisations mathématiques (BUT3, R5.Real.12)

Corrigés des TP et projet du module de Christophe Guyeux : <https://cours.gclab.fr/modelisation/>

## Organisation

Le dépôt contient deux parties, rangées dans deux dossiers séparés :

- **`tp/`** : mes solutions aux TP du module, une par carnet ;
- **`projet/`** : le projet personnel, *Terminal Quest* (la partie notée).

| Dossier | Contenu |
|---|---|
| `tp/tp1/tp1_matrice_svd.ipynb` | TP1. Ce qu'une matrice sait faire : SVD, troncature, Eckart-Young, rang effectif, puissance itérée |
| `tp/tp2/tp2_marche_aleatoire.ipynb` | TP2. La marche aléatoire : matrice de transition, PageRank, modèle de langage par bigrammes, entropie |
| `tp/tp3/tp3_gradient_bifurcation.ipynb` | TP3. Dériver, descendre, diverger : nombres duaux, descente de gradient, conditionnement, bifurcations |
| `projet/` | Projet personnel : *Terminal Quest*, un RPG textuel dont chaque mécanique repose sur une notion du module (SVD et rang faible, méthodes itératives, chaînes de Markov, PageRank, n-grammes et entropie, dérivation automatique, descente de gradient, conditionnement). Voir `projet/README.md` et `projet/analyse.ipynb` |

Chaque carnet suit les étapes de l'énoncé : code, résultats, puis une réponse rédigée pour chaque exercice.
Les sections **Pour aller plus loin** sont des tests personnels en plus de l'énoncé, par exemple :
- TP1 : comparaison de la troncature à d'autres approximations de rang k, débruitage au rang effectif, déflation pour σ₂ ;
- TP2 : distribution stationnaire comme vecteur propre et vitesse en |λ₂|ⁿ, PageRank avec puits comparé à networkx, modèles à contexte plus long et leurs limites ;
- TP3 : Newton avec dérivée automatique, trajectoires sur Rosenbrock, pas optimal 2/(L + μ), exposant de Lyapunov.

## Installation

Testé avec Python 3.12. Depuis la racine du dépôt :

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install notebook
```

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install notebook
```

Sur Debian ou Ubuntu, si la création de l'environnement échoue, installer d'abord le module venv :
`sudo apt install python3-venv`.

## Lancer les carnets

```powershell
.venv\Scripts\jupyter notebook
```

```bash
.venv/bin/jupyter notebook
```

Aucune clé d'API ni téléchargement : l'image du TP1 est fournie avec matplotlib, le corpus du TP2 est dans le carnet.
Les carnets ont été exécutés en entier et sont enregistrés avec leurs sorties.

## Lancer le jeu

```powershell
cd projet
..\.venv\Scripts\python jeu.py
```

```bash
cd projet
../.venv/bin/python jeu.py
```

On répond aux menus en tapant un numéro ; le menu « Comment jouer » explique les règles.
Plus de détails dans `projet/README.md`.

## Usage de l'IA

Les TP ont été réalisés par mes soins : j'ai écrit le code et rédigé les réponses moi-même, en sollicitant ponctuellement un assistant IA (Claude) pour m'aider à débloquer certains points techniques ou théoriques sur lesquels j'étais moins à l'aise.

Chaque carnet a été exécuté en entier sans erreur et chaque valeur a été comparée aux « résultats attendus » de l'énoncé. Lorsque mes tests personnels donnaient un résultat inattendu, j'ai analysé et corrigé ma réponse plutôt que de forcer le résultat : par exemple, au TP1, en constatant que la première couche de la SVD ne porte pas uniquement la luminosité moyenne, ou au TP3, en observant que le pas « optimal » `2/(L + μ)` est légèrement moins bon que `1,9/L` après 200 itérations quand `κ` est grand.

Pour le projet, la démarche a été davantage collaborative : les idées de jeu et les mécaniques retenues viennent de moi, tandis que le code, le carnet `projet/analyse.ipynb` et les premières versions des textes ont été co-écrits avec Claude. Le carnet a été exécuté en entier, et chaque lecture a été vérifiée contre les figures et les valeurs obtenues. Plusieurs défauts trouvés en jouant ont été corrigés et sont documentés dans le carnet : noms illisibles avec un lissage additif seul, mobs figés sur une seule action quand le gain n'est pas normalisé, Directeur bloqué par la saturation de la sigmoïde, puis Directeur qui extrapolait après deux combats, corrigé par une région de confiance. Les axes de style (SVD) ont été validés sur des bots dont on connaît le profil, et Jacobi et Gauss-Seidel ont été comparés à `np.linalg.solve`.

Si je devais estimer la répartition de l'IA sur le projet, je dirais : **40 % moi et 60 % Claude** (les TP restant très majoritairement mon travail personnel).