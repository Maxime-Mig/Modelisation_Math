"""Le Directeur : difficulté adaptative par descente de gradient.

Objectif : que chaque combat laisse le héros « à moitié mort » : il doit finir le
combat avec une fraction h* = 0,5 des PV qu'il avait en l'entamant.

Deux descentes de gradient, toutes deux avec la dérivation automatique :
1. Ajuster un modèle h(d) = σ(a − b·d) aux combats déjà joués (d = difficulté utilisée,
   h = fraction de PV conservée, 0 si le héros est mort). On minimise l'ENTROPIE CROISÉE
   (convexe en (a, b)) plutôt que l'erreur quadratique (non convexe, plateaux quand σ sature),
   et on CENTRE d pour que le problème soit bien conditionné (voir le carnet d'analyse).
2. Choisir la prochaine difficulté d en minimisant (a − b·d − logit h*)², c'est-à-dire
   l'écart mesuré AVANT la sigmoïde : minimiser (σ(a − b·d) − h*)² cale dès que σ sature
   (gradient presque nul), ce qu'on a observé dans une première version.
   La descente est PROJETÉE sur une région de confiance : d varie d'au plus 25 % par combat,
   et dans le sens indiqué par le dernier combat (jamais plus dur juste après une défaite).
   Le modèle n'est fiable que près des difficultés déjà jouées : sans cette région, deux
   combats faciles suffisaient pour qu'il extrapole et passe d'un coup de d = 1 à d ≈ 5,
   et il lui arrivait de durcir le jeu juste après une mort (voir le carnet).
La difficulté multiplie les PV et l'attaque des mobs.
"""

import numpy as np

import autodiff as ad

CIBLE = 0.5
D_MIN, D_MAX = 0.3, 6.0
FENETRE = 40
CONFIANCE = 1.25  # la difficulté change au plus de ×1,25 (ou ÷1,25) après chaque combat


def entropie_croisee(params, z, hs):
    """Perte logistique moyenne, h ∈ [0, 1] (étiquettes « douces »)."""
    alpha, beta = params
    total = 0.0
    for zi, h in zip(z, hs):
        p = ad.sigmoide(alpha - beta * zi)
        total = total - (h * ad.log(p + 1e-9) + (1 - h) * ad.log(1 - p + 1e-9))
    return total * (1.0 / len(z))


def erreur_quadratique(params, z, hs):
    """L'autre choix possible (non convexe) : gardé pour la comparaison du carnet."""
    alpha, beta = params
    total = 0.0
    for zi, h in zip(z, hs):
        total = total + (ad.sigmoide(alpha - beta * zi) - h) ** 2
    return total * (1.0 / len(z))


class Directeur:
    def __init__(self, historique=None, params=(1.0, 1.0), difficulte=1.0, confiance=CONFIANCE):
        self.historique = list(historique or [])  # [(d, h), ...]
        self.params = np.array(params, dtype=float)  # (a, b) de h(d) = σ(a − b·d)
        self.difficulte = float(difficulte)
        self.confiance = confiance  # np.inf : pas de région de confiance (ancienne version)

    def ajuster_modele(self, pas=4.0, etapes=60, perte=entropie_croisee):
        if len(self.historique) < 2:
            return []
        ds, hs = map(np.array, zip(*self.historique[-FENETRE:]))
        centre, echelle = ds.mean(), max(ds.std(), 1e-3)
        z = (ds - centre) / echelle  # d standardisé : Hessienne proche d'un multiple de l'identité
        a, b = self.params
        theta = np.array([a - b * centre, b * echelle])  # h = σ(α − β·z)
        pertes = []
        for _ in range(etapes):
            val, g = ad.gradient(lambda p: perte(p, z, hs), theta)
            pertes.append(val)
            theta -= pas * g
        alpha, beta = theta
        b = max(beta / echelle, 0.05)  # plus difficile ⇒ moins de PV conservés, toujours
        self.params = np.array([alpha + b * centre, b])
        return pertes

    def choisir_difficulte(self, etapes=20):
        """Descente de gradient projetée sur la région de confiance autour de la difficulté actuelle."""
        a, b = map(float, self.params)
        cible = np.log(CIBLE / (1 - CIBLE))
        d = np.array([self.difficulte])
        bas = max(D_MIN, self.difficulte / self.confiance)
        haut = min(D_MAX, self.difficulte * self.confiance)
        if np.isfinite(self.confiance) and self.historique:  # dans le sens indiqué par le dernier combat
            dernier_h = self.historique[-1][1]
            if dernier_h < CIBLE:
                haut = min(haut, self.difficulte)
            elif dernier_h > CIBLE:
                bas = max(bas, self.difficulte)
        pas = 0.4 / b**2  # 1 / (constante de Lipschitz du gradient), à 0,8 près
        for _ in range(etapes):
            _, g = ad.gradient(lambda x: (a - b * x[0] - cible) ** 2, d)
            d = np.clip(d - pas * g, bas, haut)
        self.difficulte = float(d[0])
        return self.difficulte

    def difficulte_du_combat(self, rng):
        """Un peu de bruit : sans variation de d, (a, b) ne serait pas identifiable."""
        return float(np.clip(self.difficulte * np.exp(rng.normal(0, 0.15)), D_MIN, D_MAX))

    def enregistrer(self, d, h):
        self.historique.append((float(d), float(h)))
        self.ajuster_modele()
        self.choisir_difficulte()

    def prediction(self, d):
        a, b = self.params
        return 1 / (1 + np.exp(-(a - b * np.asarray(d))))

    def vers_json(self):
        return {"historique": self.historique[-60:], "params": self.params.tolist(),
                "difficulte": self.difficulte}
