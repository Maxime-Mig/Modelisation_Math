"""Approximation de rang faible (SVD) : deux usages dans le jeu.

1. Les styles de jeu. Chaque expédition est résumée par 9 fréquences : 4 actions de combat
   (part des tours où le héros attaque, pare, se soigne, fuit) et 5 actions d'exploration
   (part des choix qui sont un événement, un déplacement, un repos, une potion, la carte).
   On empile les expéditions dans une matrice X (une ligne par expédition), on la centre,
   et la SVD  X − x̄ = U Σ Vᵀ  donne les axes de style : chaque ligne de Vᵀ dit quelles
   habitudes vont ensemble, UΣ place chaque expédition sur ces axes.

2. Le bestiaire en rang 1. On empile les matrices de transition des 4 espèces (une ligne
   de 16 nombres par espèce) et on garde le rang 1 : chaque espèce devient un multiple
   d'une même « personnalité commune ». Le reste mesure ce que chaque espèce a d'original.
"""

import numpy as np

from mobs import ACTIONS_HEROS, ACTIONS_MOB, NOMS_ESPECES

EXPLORATION = ["evenement", "aller", "repos", "potion", "carte"]
HABITUDES = ACTIONS_HEROS + ["Événement", "Déplacement", "Repos", "Potion", "Carte"]
SURNOMS = {"Attaquer": "le Bourrin", "Parer": "le Mur", "Se soigner": "l'Infirmier", "Fuir": "le Fuyard",
           "Événement": "le Curieux", "Déplacement": "le Fonceur", "Repos": "le Dormeur",
           "Potion": "le Buveur de potions", "Carte": "le Touriste"}


# =============================================================================
# 1. Styles de jeu
# =============================================================================
def profil_expedition(compteurs):
    """Les 9 fréquences d'une expédition, ou None si elle n'a eu aucun combat."""
    combat = np.array([compteurs.get(a, 0) for a in ACTIONS_HEROS], dtype=float)
    explo = np.array([compteurs.get(a, 0) for a in EXPLORATION], dtype=float)
    if combat.sum() == 0 or explo.sum() == 0:
        return None
    return np.concatenate([combat / combat.sum(), explo / explo.sum()])


def matrice_styles(journal):
    lignes = [e for e in journal if e.get("profil")]
    return np.array([e["profil"] for e in lignes]), lignes


def axes_de_style(X):
    """SVD de la matrice centrée. Le signe de chaque axe est fixé pour que sa plus grande
    composante (en valeur absolue) soit positive : la SVD ne définit u_k, v_k qu'au signe près."""
    moyenne = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - moyenne, full_matrices=False)
    for k in range(len(S)):
        if Vt[k, np.argmax(np.abs(Vt[k]))] < 0:
            Vt[k] *= -1
            U[:, k] *= -1
    return moyenne, U, S, Vt


def surnom(v, cote):
    """Surnom d'un côté d'un axe : l'habitude la plus forte de ce côté."""
    i = int(np.argmax(v)) if cote > 0 else int(np.argmin(v))
    return SURNOMS[HABITUDES[i]]


def intensite(c):
    """Un adverbe selon l'écart au joueur moyen (les coordonnées dépassent rarement ±0,5)."""
    return "très" if abs(c) >= 0.3 else "plutôt" if abs(c) >= 0.12 else "un peu"


def rapport_styles(journal, k=2):
    X, lignes = matrice_styles(journal)
    if len(X) < 4:
        return "\nIl faut au moins 4 expéditions (avec au moins un combat) pour analyser les styles de jeu."
    moyenne, U, S, Vt = axes_de_style(X)
    part = S**2 / (S**2).sum()
    txt = [f"\nSTYLES DE JEU — SVD de {len(X)} expéditions × {len(HABITUDES)} habitudes (matrice centrée)",
           "Valeurs singulières : " + ", ".join(f"{s:.2f}" for s in S[:6]),
           f"Les {k} premiers axes expliquent {100 * part[:k].sum():.0f} % des différences entre expéditions."]
    for i in range(k):
        txt.append(f"  Axe {i + 1} ({100 * part[i]:.0f} %) : {surnom(Vt[i], -1)}  ←→  {surnom(Vt[i], +1)}")
    coords = (X - moyenne) @ Vt[:k].T  # = (U Σ)[:, :k]
    txt.append("Sur chaque axe, une coordonnée négative tire vers le surnom de gauche, une positive vers celui de "
               "droite ;\n0 correspond au joueur moyen.")
    txt.append("\nOù se placent les héros (moyenne de leurs expéditions) :")
    for perso in dict.fromkeys(e["perso"] for e in lignes):
        c = coords[[e["perso"] == perso for e in lignes]].mean(axis=0)
        i = int(np.argmax(np.abs(c)))
        style = f"{intensite(c[i])} {surnom(Vt[i], np.sign(c[i]))}" if abs(c[i]) >= 0.05 else "équilibré(e)"
        txt.append(f"  {perso:<28} axe 1 : {c[0]:+.2f}   axe 2 : {c[1]:+.2f}   → {style}")
    derniere = coords[-1]
    i = int(np.argmax(np.abs(derniere)))
    if abs(derniere[i]) < 0.05:
        txt.append(f"\nTa dernière expédition : équilibrée (proche du joueur moyen).")
    else:
        txt.append(f"\nTa dernière expédition : {intensite(derniere[i])} « {surnom(Vt[i], np.sign(derniere[i]))} » "
                   f"(axe {i + 1} : {derniere[i]:+.2f}).")
    return "\n".join(txt)


# =============================================================================
# 2. Le bestiaire en rang 1
# =============================================================================
def personnalite_commune(cerveaux):
    """SVD de la matrice 4 × 16 des transitions des espèces, réduite au rang 1."""
    especes = list(cerveaux)
    M = np.array([cerveaux[e].P.ravel() for e in especes])
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    M1 = S[0] * np.outer(U[:, 0], Vt[0])
    # M est positive : u₁ et v₁ sont de signe constant (Perron-Frobenius), on les prend positifs
    commune = np.abs(Vt[0]).reshape(4, 4)
    commune /= commune.sum(axis=1, keepdims=True)
    reste = np.linalg.norm(M - M1, axis=1) / np.linalg.norm(M, axis=1)
    return {"especes": especes, "M": M, "S": S, "M1": M1, "commune": commune, "reste": reste,
            "energie": S[0] ** 2 / (S**2).sum()}


def rapport_bestiaire(cerveaux):
    r = personnalite_commune(cerveaux)
    txt = ["\nPERSONNALITÉ COMMUNE DES MOBS — approximation de rang 1 (SVD)",
           "Valeurs singulières : " + ", ".join(f"{s:.3f}" for s in r["S"]),
           f"Le rang 1 garde {100 * r['energie']:.1f} % de l'énergie (Σσ²) : "
           "au fond, tous les mobs se ressemblent.",
           "  personnalité commune (ligne = coup précédent, colonne = coup suivant) :",
           f"    {'':<9}" + "".join(f"{a:>9}" for a in ACTIONS_MOB)]
    for i, ligne in enumerate(r["commune"]):
        txt.append(f"    {ACTIONS_MOB[i]:<9}" + "".join(f"{p:9.2f}" for p in ligne))
    txt.append("  Ce qui n'entre pas dans le rang 1 (écart relatif à la personnalité commune) :")
    for e, x in zip(r["especes"], r["reste"]):
        txt.append(f"    {NOMS_ESPECES[e]:<10} {100 * x:5.1f} %")
    plus = r["especes"][int(np.argmax(r["reste"]))]
    txt.append(f"  L'espèce la plus originale : {NOMS_ESPECES[plus].lower()}.")
    return "\n".join(txt)
