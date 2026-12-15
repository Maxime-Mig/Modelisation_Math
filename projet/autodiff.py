"""Dérivation automatique en mode direct (forward), par nombres duaux.

Un Dual porte une valeur et son gradient par rapport à n paramètres :
    x = (valeur, grad)   avec grad un vecteur numpy de taille n.
Chaque opération applique la règle de dérivation correspondante, donc une seule
évaluation de la fonction donne la valeur ET le gradient complet.

C'est la version « vectorielle » des nombres duaux du TP3 : au lieu d'un seul
epsilon, on propage n directions à la fois.
"""

import math

import numpy as np


class Dual:
    __slots__ = ("val", "grad")

    def __init__(self, val, grad):
        self.val = float(val)
        self.grad = np.asarray(grad, dtype=float)

    # --- constructeurs -------------------------------------------------------
    @staticmethod
    def constante(c, n):
        return Dual(c, np.zeros(n))

    @staticmethod
    def variables(valeurs):
        """Transforme un vecteur de paramètres en liste de Dual indépendants."""
        valeurs = np.asarray(valeurs, dtype=float).ravel()
        n = len(valeurs)
        return [Dual(v, np.eye(n)[i]) for i, v in enumerate(valeurs)]

    def _lift(self, autre):
        return autre if isinstance(autre, Dual) else Dual(autre, np.zeros_like(self.grad))

    # --- arithmétique --------------------------------------------------------
    def __add__(self, o):
        o = self._lift(o)
        return Dual(self.val + o.val, self.grad + o.grad)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.val, -self.grad)

    def __sub__(self, o):
        return self + (-self._lift(o))

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        o = self._lift(o)
        return Dual(self.val * o.val, self.grad * o.val + o.grad * self.val)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        return Dual(self.val / o.val, (self.grad * o.val - o.grad * self.val) / o.val**2)

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def __pow__(self, p):
        # puissance réelle constante uniquement
        return Dual(self.val**p, p * self.val ** (p - 1) * self.grad)

    def __repr__(self):
        return f"Dual({self.val:.4g}, grad={np.round(self.grad, 4)})"


# --- fonctions usuelles -------------------------------------------------------
def exp(x):
    if isinstance(x, Dual):
        e = math.exp(x.val)
        return Dual(e, e * x.grad)
    return math.exp(x)


def log(x):
    if isinstance(x, Dual):
        return Dual(math.log(x.val), x.grad / x.val)
    return math.log(x)


def sigmoide(x):
    return 1 / (1 + exp(-x))


def softmax(ligne):
    """Softmax d'une liste de Dual (ou de flottants), stabilisée."""
    m = max(v.val if isinstance(v, Dual) else v for v in ligne)
    e = [exp(v - m) for v in ligne]
    s = sum(e[1:], e[0])
    return [v / s for v in e]


def valeur(x):
    return x.val if isinstance(x, Dual) else float(x)


def gradient(f, theta):
    """Renvoie (f(theta), ∇f(theta)) en une seule évaluation de f."""
    sortie = f(Dual.variables(theta))
    return sortie.val, sortie.grad.reshape(np.shape(theta))


def gradient_differences_finies(f_float, theta, h=1e-6):
    """Contrôle : gradient par différences finies centrées (2n évaluations)."""
    theta = np.asarray(theta, dtype=float)
    g = np.zeros_like(theta)
    for i in np.ndindex(theta.shape):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += h
        tm[i] -= h
        g[i] = (f_float(tp) - f_float(tm)) / (2 * h)
    return g
