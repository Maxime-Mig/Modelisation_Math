"""Les mobs : comportement en chaîne de Markov, appris par descente de gradient.

Chaque espèce a une matrice de transition P entre ses 4 actions
(Frapper, Charger, Insulter, Dormir) : l'action du tour suivant dépend de celle
du tour courant. P est paramétrée par des logits Θ (4×4) : P = softmax ligne par ligne.

Après chaque combat, l'espèce s'adapte au héros : elle maximise
    J(Θ) = π(Θ)ᵀ G q  +  τ · H(π(Θ))
- π(Θ) : distribution stationnaire de P(Θ), calculée par la méthode de la puissance ;
- G    : gain moyen du mob pour chaque couple (action du mob, action du héros) ;
- q    : fréquences des actions du héros observées jusqu'ici (tous joueurs confondus) ;
- H    : entropie de π, pour que le mob reste un peu imprévisible (et continue d'insulter).
G est normalisé (divisé par son plus grand coefficient) avant chaque apprentissage.
Le gradient ∇J traverse les 40 itérations de la méthode de la puissance : il est
calculé par dérivation automatique (autodiff.py), sans formule à la main.
"""

import numpy as np

import autodiff as ad

ACTIONS_MOB = ["Frapper", "Charger", "Insulter", "Dormir"]
ACTIONS_HEROS = ["Attaquer", "Parer", "Se soigner", "Fuir"]
FRAPPER, CHARGER, INSULTER, DORMIR = range(4)
ATTAQUER, PARER, SOIGNER, FUIR = range(4)

ESPECES = {
    #             pv  atk def  or   corpus du nom   logits initiaux (caractère)
    "gobelin":   (4,  3,  0,   2,   "monstres", [2.0, 0.5, 1.5, 0.0]),
    "gelee":     (6,  2,  1,   2,   "fromages", [1.0, 0.0, 0.5, 2.0]),
    "squelette": (5,  3,  1,   3,   "monstres", [1.0, 2.0, 0.5, 0.0]),
    "boss":      (14, 4,  1,  15,   "monstres", [1.5, 1.5, 1.0, 0.0]),
}
NOMS_ESPECES = {"gobelin": "Gobelin", "gelee": "Gelée", "squelette": "Squelette", "boss": "Boss"}


# =============================================================================
# Résolution d'un tour (aléatoire en jeu, en espérance pour l'apprentissage)
# =============================================================================
def reduction(defense):
    """Part des dégâts qui passe l'armure : 5 / (5 + défense). Jamais nulle."""
    return 5 / (5 + defense)


def resoudre(a_mob, a_heros, mob, heros, rng=None):
    """Renvoie (dégâts au héros, dégâts au mob, soin du héros, fuite).

    Avec rng=None, chaque quantité est une espérance (utilisée pour construire G).
    """
    def tirage(p):
        return p if rng is None else float(rng.random() < p)

    # --- le héros frappe ? ---
    degats_mob = 0.0
    if a_heros == ATTAQUER:
        base = heros["atk"] * reduction(mob["def"])
        crit = tirage(min(0.5, 0.05 * heros["chance"]))
        d = base * (1 + crit)
        if a_mob == INSULTER:
            d *= 0.5  # le héros est vexé
        if a_mob == DORMIR:
            d *= 2
        degats_mob += d

    # --- fuite ---
    fuite = 0.0
    if a_heros == FUIR:
        fuite = 1.0 if a_mob == DORMIR else tirage(min(0.9, 0.35 + 0.05 * heros["chance"]))

    # --- le mob frappe ? ---
    degats_heros = 0.0
    if a_mob in (FRAPPER, CHARGER):
        brut, p_touche = (mob["atk"], 0.9) if a_mob == FRAPPER else (2 * mob["atk"], 0.6)
        defense = heros["def"] * (3 if a_heros == PARER else 1)
        degats_heros = tirage(p_touche) * brut * reduction(defense) * (1 - fuite)
        if a_mob == CHARGER and a_heros == PARER:
            degats_mob += heros["atk"]  # riposte : la charge ouvre la garde

    soin = 0.3 * heros["pv_max"] if a_heros == SOIGNER else 0.0
    if rng is not None:  # en jeu, des PV entiers
        degats_heros, degats_mob, soin = (int(x + 0.5) for x in (degats_heros, degats_mob, soin))
    return degats_heros, degats_mob, soin, fuite


def matrice_gains(mob, heros):
    """G[m, h] = gain moyen du mob : dégâts infligés − dégâts subis − soins du héros
    − pénalité si le héros s'échappe."""
    G = np.zeros((4, 4))
    for m in range(4):
        for h in range(4):
            dh, dm, soin, fuite = resoudre(m, h, mob, heros)
            G[m, h] = dh - dm - soin - 3.0 * fuite
    return G


# =============================================================================
# Le cerveau d'une espèce
# =============================================================================
def stationnaire_dual(P, iterations=40):
    """Méthode de la puissance écrite pour des Dual (ou des flottants)."""
    n = len(P)
    pi = [1.0 / n] * n
    for _ in range(iterations):
        pi = [sum((pi[i] * P[i][j] for i in range(1, n)), pi[0] * P[0][j]) for j in range(n)]
    return pi


def perte(theta_plat, G, q, tau):
    """−J(Θ). theta_plat : liste de 16 Dual (ou flottants)."""
    P = [ad.softmax(theta_plat[4 * i : 4 * i + 4]) for i in range(4)]
    pi = stationnaire_dual(P)
    Gq = G @ q
    gain = sum((pi[m] * Gq[m] for m in range(1, 4)), pi[0] * Gq[0])
    entropie = -sum((p * ad.log(p) for p in pi[1:]), pi[0] * ad.log(pi[0]))
    return -(gain + tau * entropie)


class Cerveau:
    def __init__(self, espece, theta=None, comptes=None):
        self.espece = espece
        if theta is None:
            init = np.array(ESPECES[espece][5])
            theta = np.tile(init, (4, 1)) + np.eye(4) * 0.5  # léger goût pour la répétition
        self.theta = np.array(theta, dtype=float)
        self.comptes = np.ones(4) if comptes is None else np.array(comptes, dtype=float)

    @property
    def P(self):
        e = np.exp(self.theta - self.theta.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    @property
    def pi(self):
        return np.array(stationnaire_dual(self.P.tolist(), iterations=200))

    @property
    def q(self):
        return self.comptes / self.comptes.sum()

    def action(self, precedente, rng):
        if precedente is None:
            return int(rng.choice(4, p=self.pi))
        return int(rng.choice(4, p=self.P[precedente]))

    def observer(self, action_heros):
        self.comptes[action_heros] += 1

    def apprendre(self, G, pas=2.0, etapes=15, tau=0.15, normaliser=True):
        """Quelques pas de descente de gradient sur −J. Renvoie l'historique de J.

        G est divisé par max |G_ij| : sinon le pas effectif grandit avec les stats des
        héros et des mobs, le softmax sature et le mob reste bloqué sur une seule action
        (voir le carnet, § 4).
        """
        if normaliser:
            G = G / max(np.abs(G).max(), 1e-9)
        historique = []
        for _ in range(etapes):
            val, grad = ad.gradient(lambda th: perte(th, G, self.q, tau), self.theta.ravel())
            historique.append(-val)
            self.theta -= pas * grad.reshape(4, 4)
        return historique

    def resume(self):
        pi = self.pi
        return ", ".join(f"{a} {100 * p:.0f} %" for a, p in zip(ACTIONS_MOB, pi))

    def vers_json(self):
        return {"theta": self.theta.tolist(), "comptes": self.comptes.tolist()}
