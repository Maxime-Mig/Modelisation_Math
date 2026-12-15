"""Modèles de langue élémentaires : noms de mobs (n-grammes de caractères)
et dialogues de PNJ (bigrammes de mots, mélange de deux styles).

Notions : chaîne de Markov sur les symboles, lissage, perplexité, entropie.
"""

from collections import Counter, defaultdict

import numpy as np

DEBUT, FIN = "^", "$"


# =============================================================================
# 1. Noms de mobs : n-grammes de caractères
# =============================================================================
class ModeleNoms:
    """P(c_t | c_{t-n} ... c_{t-1}), lissé par repli vers l'ordre inférieur :

        P_n(c | ctx) = (N(ctx, c) + β · P_{n-1}(c | ctx privé de sa 1re lettre)) / (N(ctx) + β)

    et à l'ordre 0, lissage additif (α). Un contexte jamais vu redonne exactement
    l'ordre inférieur, au lieu d'une loi uniforme qui produirait du charabia.
    """

    def __init__(self, noms, ordre=2, alpha=0.1, beta=1.0):
        self.ordre = ordre
        self.alpha, self.beta = alpha, beta
        self.noms = set(noms)
        self.alphabet = sorted(set("".join(noms)) | {FIN})
        self.index = {c: i for i, c in enumerate(self.alphabet)}
        self.comptes_par_ordre = []
        for k in range(ordre + 1):
            comptes = defaultdict(Counter)
            for nom in noms:
                mot = DEBUT * k + nom + FIN
                for t in range(k, len(mot)):
                    comptes[mot[t - k : t]][mot[t]] += 1
            self.comptes_par_ordre.append(comptes)
        self.comptes = self.comptes_par_ordre[ordre]
        self._cache = {}

    def _vecteur(self, c):
        v = np.zeros(len(self.alphabet))
        for car, k in c.items():
            v[self.index[car]] += k
        return v

    def distribution(self, contexte):
        """Vecteur de probabilités sur l'alphabet après ce contexte."""
        if contexte not in self._cache:
            k = len(contexte)
            v = self._vecteur(self.comptes_par_ordre[k].get(contexte, Counter()))
            if k == 0:
                p = (v + self.alpha) / (v.sum() + self.alpha * len(v))
            else:
                p = (v + self.beta * self.distribution(contexte[1:])) / (v.sum() + self.beta)
            self._cache[contexte] = p
        return self._cache[contexte]

    def generer(self, rng, longueur_min=3, longueur_max=11, temperature=1.0):
        while True:
            ctx, nom = DEBUT * self.ordre, ""
            while len(nom) < longueur_max:
                p = self.distribution(ctx[len(ctx) - self.ordre :])
                if temperature != 1.0:
                    p = p ** (1 / temperature)
                    p /= p.sum()
                car = self.alphabet[rng.choice(len(p), p=p)]
                if car == FIN:
                    break
                nom += car
                ctx += car
            if len(nom) >= longueur_min:
                return nom

    def log_vraisemblance(self, nom):
        """log P(nom) en nats (symbole de fin compris)."""
        mot = DEBUT * self.ordre + nom + FIN
        lp = 0.0
        for t in range(self.ordre, len(mot)):
            car = mot[t]
            if car not in self.index:  # caractère jamais vu
                return -np.inf
            lp += np.log(self.distribution(mot[t - self.ordre : t])[self.index[car]])
        return lp

    def perplexite(self, nom):
        """exp(entropie croisée par symbole) : « à quel point ce nom surprend le modèle »."""
        return float(np.exp(-self.log_vraisemblance(nom) / (len(nom) + 1)))

    def perplexite_corpus(self, noms):
        lp = sum(self.log_vraisemblance(n) for n in noms)
        nb = sum(len(n) + 1 for n in noms)
        return float(np.exp(-lp / nb))

    def entropie_conditionnelle(self):
        """H(C_t | contexte) en bits, contextes pondérés par leur fréquence."""
        total = sum(sum(c.values()) for c in self.comptes.values())
        h = 0.0
        for ctx, c in self.comptes.items():
            p_ctx = sum(c.values()) / total
            p = self.distribution(ctx)
            h += p_ctx * -(p * np.log2(p)).sum()
        return h


class GenerateurMobs:
    """Donne un nom à chaque mob, et une rareté tirée de la perplexité du nom.

    Les noms improbables (perplexité dans le top 10 %) sont « légendaires ».
    Les mobs faibles utilisent un modèle d'ordre bas (noms chaotiques),
    les boss un modèle d'ordre élevé (noms qui sonnent « sérieux »).
    """

    def __init__(self, corpus, rng, ordres=(1, 2, 3)):
        self.rng = rng
        self.modeles = {o: ModeleNoms(corpus, ordre=o) for o in ordres}
        # le juge de la rareté : un modèle d'ordre 2 fixe
        self.juge = self.modeles[2] if 2 in self.modeles else self.modeles[ordres[0]]
        echantillon = [self.juge.perplexite(self.modeles[o].generer(rng)) for o in ordres for _ in range(150)]
        self.seuils = np.quantile(echantillon, [0.6, 0.9])

    def nom(self, ordre):
        n = self.modeles[ordre].generer(self.rng)
        perp = self.juge.perplexite(n)
        if perp >= self.seuils[1]:
            rarete = "légendaire"
        elif perp >= self.seuils[0]:
            rarete = "rare"
        else:
            rarete = "commun"
        return n.capitalize(), rarete, perp


# =============================================================================
# 2. Dialogues : bigrammes de mots, interpolation entre deux styles
# =============================================================================
def tokeniser(phrase):
    return ["<s>"] + phrase.split() + ["</s>"]


class Bigrammes:
    """P(w | précédent) lissé vers les unigrammes (lissage de Dirichlet)."""

    def __init__(self, phrases, vocab, beta=0.2):
        self.vocab = vocab
        self.idx = {w: i for i, w in enumerate(vocab)}
        self.beta = beta
        V = len(vocab)
        uni = np.full(V, 0.01)
        self.big = defaultdict(lambda: np.zeros(V))
        for ph in phrases:
            tk = tokeniser(ph)
            for a, b in zip(tk, tk[1:]):
                uni[self.idx[b]] += 1
                self.big[a][self.idx[b]] += 1
        self.uni = uni / uni.sum()

    def distribution(self, prec):
        c = self.big[prec] if prec in self.big else None
        if c is None:
            return self.uni
        return (c + self.beta * self.uni) / (c.sum() + self.beta)


class ModeleDialogue:
    """P(w | prec) = λ P_A(w | prec) + (1 − λ) P_B(w | prec)."""

    def __init__(self, phrases_a, phrases_b, beta=0.2):
        mots = {w for ph in phrases_a + phrases_b for w in tokeniser(ph)} - {"<s>"}
        self.vocab = sorted(mots)
        self.A = Bigrammes(phrases_a, self.vocab, beta)
        self.B = Bigrammes(phrases_b, self.vocab, beta)

    def distribution(self, prec, lam):
        return lam * self.A.distribution(prec) + (1 - lam) * self.B.distribution(prec)

    def generer(self, rng, lam, longueur_min=5, longueur_max=22):
        while True:
            prec, mots = "<s>", []
            for _ in range(longueur_max):
                p = self.distribution(prec, lam)
                w = self.vocab[rng.choice(len(p), p=p)]
                if w == "</s>":
                    break
                mots.append(w)
                prec = w
            if len(mots) >= longueur_min:
                return mettre_en_forme(mots)

    def perplexite(self, phrases, lam):
        lp, n = 0.0, 0
        for ph in phrases:
            tk = tokeniser(ph)
            for a, b in zip(tk, tk[1:]):
                lp += np.log(self.distribution(a, lam)[self.vocab.index(b)])
                n += 1
        return float(np.exp(-lp / n))


def mettre_en_forme(mots):
    s = " ".join(mots).replace(" .", ".").replace(" ,", ",")
    return (s[:1].upper() + s[1:]) if s else "..."
