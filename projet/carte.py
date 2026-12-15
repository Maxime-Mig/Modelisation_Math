"""La carte du monde : deux graphes sur les mêmes zones.

- Les ROUTES (matrice R, 0/1) : où le joueur peut aller. PageRank sur ce graphe
  décide où s'installent le boss (« il veut de la visibilité ») et le marchand.
- Les PATROUILLES de mobs : une chaîne de Markov P (lignes stochastiques) construite
  à partir des routes et de l'« attrait » de chaque zone. Sa distribution
  stationnaire π donne la probabilité de rencontre dans chaque zone, et la zone
  au π le plus faible (la plus paumée) cache le trésor.
- Le héros qui se perd suit les patrouilles. Le nombre moyen de pas avant de tomber
  sur le boss, depuis chaque zone, est la solution t de (I − Q) t = 1, où Q est P
  privée de la ligne et de la colonne du boss. On le résout par Jacobi ou Gauss-Seidel.

Les choix du joueur modifient R et l'attrait : π et PageRank sont recalculés,
la carte change (le boss peut déménager).
"""

import numpy as np

ZONES = [
    "Mouillebœuf-sur-Flaque",
    "Forêt Humide",
    "Taverne du Poney Dépressif",
    "Marais Odorant",
    "Mine Pas Si Abandonnée",
    "Cimetière Bruyant",
    "Tour du Mage Stagiaire",
    "Château en Ruines",
    "Sommet du Mont Ventru",
]
VILLAGE = 0

ROUTES_INITIALES = [
    (0, 1), (0, 2), (1, 2), (1, 3), (1, 5), (2, 4), (3, 4),
    (3, 5), (4, 7), (5, 6), (5, 7), (6, 7), (6, 8), (7, 8),
]

ATTRAIT_INITIAL = [0.5, 1.2, 1.0, 1.5, 1.3, 1.8, 0.8, 1.6, 1.0]

# Mob typique de chaque zone (espèce) et niveau (ordre du n-gramme du nom)
MOBS_DE_ZONE = {
    0: ("gobelin", 1), 1: ("gobelin", 1), 2: ("gelee", 1), 3: ("gelee", 2),
    4: ("gobelin", 2), 5: ("squelette", 2), 6: ("gelee", 2), 7: ("squelette", 3),
    8: ("squelette", 3),
}

# Un PNJ par zone, et son mélange de styles λ (1 = épique pur, 0 = notice de montage pure)
PNJ = {
    0: ("le chef du village", 0.85),
    1: ("un druide enrhumé", 0.7),
    2: ("l'aubergiste", 0.5),
    3: ("une grenouille qui parle", 0.6),
    4: ("un nain syndiqué", 0.3),
    5: ("un fantôme administratif", 0.15),
    6: ("le mage stagiaire", 0.4),
    7: ("un chevalier fatigué", 0.9),
    8: ("un ermite connecté", 0.2),
}

# Événements : une fois par zone. Effets :
#   ("attrait", zone, facteur)        les patrouilles aiment plus/moins la zone
#   ("route", i, j, ajouter, double)  ajoute/retire une route (double = dans les deux sens)
#   ("stat", nom, delta) / ("or", delta)   appliqués au héros par le jeu
EVENEMENTS = {
    0: [("Poser des pièges à l'entrée du village", [("attrait", 0, 0.3)]),
        ("Organiser une fête (les mobs sont invités)", [("attrait", 0, 2.5), ("or", 3)])],
    1: [("Tailler un raccourci vers le Château", [("route", 1, 7, True, True)]),
        ("Faire un câlin à un arbre", [("stat", "pv", 3)])],
    2: [("Mettre le feu à la taverne", [("route", 2, 4, False, True), ("attrait", 2, 0.2)]),
        ("Payer une tournée générale (−2 or)", [("attrait", 2, 3.0), ("or", -2)])],
    3: [("Assécher le marais", [("attrait", 3, 0.3)]),
        ("Réveiller la grenouille géante", [("attrait", 3, 2.0), ("stat", "atk", 1)])],
    4: [("Ouvrir le toboggan vers le Sommet (sens unique)", [("route", 4, 8, True, False)]),
        ("Faire sauter l'entrée côté Château", [("route", 4, 7, False, True)])],
    5: [("Sonner la cloche", [("attrait", 5, 3.0)]),
        ("Remettre les morts au lit", [("attrait", 5, 0.3)])],
    6: [("Aider le stagiaire (il installe un téléporteur au village)", [("route", 6, 0, True, True)]),
        ("Voler son grimoire", [("stat", "atk", 2), ("attrait", 6, 2.5)])],
    7: [("Barricader le chemin du Sommet", [("route", 7, 8, False, True)]),
        ("Réparer le pont-levis", [("attrait", 7, 0.5), ("stat", "def", 1)])],
    8: [("Planter un drapeau", [("attrait", 8, 2.0)]),
        ("Crier très fort", [("attrait", 8, 1.5), ("attrait", 0, 1.5)])],
}


# =============================================================================
# Algorithmes : méthode de la puissance
# =============================================================================
def distribution_stationnaire(P, tol=1e-10, max_iter=10_000, historique=False):
    """π tel que π = π P, par itérations π_{k+1} = π_k P (méthode de la puissance)."""
    n = P.shape[0]
    pi = np.full(n, 1 / n)
    erreurs = []
    for k in range(1, max_iter + 1):
        nouveau = pi @ P
        err = np.abs(nouveau - pi).sum()
        erreurs.append(err)
        pi = nouveau
        if err < tol:
            break
    return (pi, k, erreurs) if historique else pi


# =============================================================================
# Méthodes itératives pour un système linéaire A x = b
# =============================================================================
def jacobi(A, b, tol=1e-10, max_iter=100_000):
    """x_{k+1} = D⁻¹ (b − (A − D) x_k) : toutes les composantes à partir de l'ancien x."""
    D = np.diag(A)
    R = A - np.diag(D)
    x = np.zeros_like(b, dtype=float)
    erreurs = []
    for _ in range(max_iter):
        nouveau = (b - R @ x) / D
        erreurs.append(np.abs(nouveau - x).max())
        x = nouveau
        if erreurs[-1] < tol:
            break
    return x, erreurs


def gauss_seidel(A, b, tol=1e-10, max_iter=100_000):
    """Comme Jacobi, mais chaque composante utilise tout de suite les valeurs déjà mises à jour."""
    n = len(b)
    x = np.zeros(n)
    erreurs = []
    for _ in range(max_iter):
        ancien = x.copy()
        for i in range(n):
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1 :] @ x[i + 1 :]) / A[i, i]
        erreurs.append(np.abs(x - ancien).max())
        if erreurs[-1] < tol:
            break
    return x, erreurs


def systeme_temps_atteinte(P, cible):
    """(I − Q) t = 1 : t_i = 1 + Σ_j Q_ij t_j, le pas fait plus la suite du trajet."""
    autres = [i for i in range(P.shape[0]) if i != cible]
    Q = P[np.ix_(autres, autres)]
    return np.eye(len(autres)) - Q, np.ones(len(autres)), autres


def temps_atteinte(P, cible, methode=gauss_seidel):
    """Nombre moyen de pas de marche aléatoire avant d'atteindre la cible, depuis chaque zone."""
    A, b, autres = systeme_temps_atteinte(P, cible)
    x, erreurs = methode(A, b)
    t = np.zeros(P.shape[0])
    t[autres] = x
    return t, len(erreurs)


def matrice_google(R, d=0.85):
    """G = d·M + (1−d)/n, M = routes normalisées par ligne, puits → uniforme."""
    n = R.shape[0]
    M = R.astype(float).copy()
    sortants = M.sum(axis=1)
    M[sortants == 0] = 1.0  # puits : on repart n'importe où
    M /= M.sum(axis=1, keepdims=True)
    return d * M + (1 - d) / n


def pagerank(R, d=0.85, tol=1e-10, historique=False):
    return distribution_stationnaire(matrice_google(R, d), tol=tol, historique=historique)


# =============================================================================
# Le monde
# =============================================================================
class Monde:
    def __init__(self):
        n = len(ZONES)
        self.n = n
        self.R = np.zeros((n, n), dtype=int)
        for i, j in ROUTES_INITIALES:
            self.R[i, j] = self.R[j, i] = 1
        self.attrait = np.array(ATTRAIT_INITIAL, dtype=float)
        self.evenements_faits = set()
        self.recalculer()

    # --- chaîne des patrouilles ---------------------------------------------
    def matrice_patrouille(self):
        """P_ij ∝ R_ij · attrait_j, plus une boucle (les mobs traînent sur place)."""
        W = self.R * self.attrait[None, :] + np.diag(0.5 * self.attrait)
        return W / W.sum(axis=1, keepdims=True)

    def recalculer(self):
        ancien_boss = getattr(self, "boss", None)
        self.P = self.matrice_patrouille()
        self.pi = distribution_stationnaire(self.P)
        self.pr = pagerank(self.R)
        # Boss : zone de plus grand PageRank, pas au village ni juste à côté
        proches = {VILLAGE} | set(np.flatnonzero(self.R[VILLAGE]))
        candidats = [z for z in range(self.n) if z not in proches]
        self.boss = max(candidats, key=lambda z: self.pr[z])
        # Marchand : deuxième zone la plus « importante », hors village et boss
        autres = [z for z in range(self.n) if z not in (VILLAGE, self.boss)]
        self.marchand = max(autres, key=lambda z: self.pr[z])
        # Trésor : là où les patrouilles ne vont presque jamais
        self.tresor = min([z for z in autres if z != self.marchand], key=lambda z: self.pi[z])
        # Héros perdu : nombre moyen de pas jusqu'au boss (Gauss-Seidel)
        self.temps_boss, self.iterations_temps = temps_atteinte(self.P, self.boss)
        return ancien_boss is not None and ancien_boss != self.boss

    def proba_rencontre(self, z):
        if z == VILLAGE and self.attrait[VILLAGE] < 0.3:
            return 0.05
        return float(np.clip(0.15 + 0.6 * self.pi[z] / self.pi.max(), 0, 0.8))

    def voisins(self, z):
        return [int(j) for j in np.flatnonzero(self.R[z])]

    def se_perdre(self, z, rng):
        """Marche aléatoire : le héros suit les patrouilles au lieu de la carte."""
        return int(rng.choice(self.n, p=self.P[z]))

    # --- événements -----------------------------------------------------------
    def appliquer(self, effets):
        """Applique les effets sur le monde ; renvoie ceux qui concernent le héros."""
        pour_heros = []
        for e in effets:
            if e[0] == "attrait":
                self.attrait[e[1]] *= e[2]
            elif e[0] == "route":
                _, i, j, ajouter, double = e
                self.R[i, j] = int(ajouter)
                if double:
                    self.R[j, i] = int(ajouter)
            else:
                pour_heros.append(e)
        demenagement = self.recalculer()
        return pour_heros, demenagement

    # --- affichage ------------------------------------------------------------
    def dessin(self, position, decouvertes):
        lignes = ["", f"{'':<3}{'Zone':<29}{'Routes':<12}{'Danger (π)':<13}{'Importance (PR)':<17}{'Perdu ?':<9}"]
        for z in range(self.n):
            routes = ",".join(str(v + 1) for v in self.voisins(z))
            danger = "█" * int(round(40 * self.pi[z]))
            imp = "▓" * int(round(40 * self.pr[z]))
            perdu = f"{self.temps_boss[z]:.0f} pas" if z != self.boss else "-"
            marque = " ← vous" if z == position else ""
            if z in decouvertes:
                marque += " " + decouvertes[z]
            lignes.append(f"{z + 1:<3}{ZONES[z]:<29}{routes:<12}{danger:<13}{imp:<17}{perdu:<9}{marque}")
        return "\n".join(lignes)
