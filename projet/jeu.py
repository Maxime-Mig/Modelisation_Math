"""Terminal Quest : un RPG textuel où tout le monde a des stats nulles.

Lancer une partie :      python jeu.py
Parties automatiques :   python jeu.py --auto 30 --profil bourrin --graine 1

La sauvegarde (sauvegarde.json) est commune à tous les joueurs : passez-vous le
clavier, chaque expédition améliore votre personnage... et instruit les mobs.
"""

import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

import corpus
from carte import EVENEMENTS, MOBS_DE_ZONE, PNJ, VILLAGE, ZONES, Monde
from directeur import CIBLE, Directeur
from langue import GenerateurMobs, ModeleDialogue
from mobs import (ACTIONS_HEROS, ACTIONS_MOB, ATTAQUER, CHARGER, DORMIR, ESPECES, FRAPPER, FUIR, INSULTER,
                  NOMS_ESPECES, PARER, SOIGNER, Cerveau, matrice_gains, reduction, resoudre)
from rang_faible import profil_expedition, rapport_bestiaire, rapport_styles

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DOSSIER = Path(__file__).resolve().parent
MAX_ACTIONS = 80

PERSONNAGES = {
    "Gérard, barde asthmatique": {"pv_max": 9, "atk": 2, "def": 1, "chance": 3},
    "Brenda, paladine myope": {"pv_max": 12, "atk": 3, "def": 1, "chance": 0},
    "Kévin, mage stagiaire": {"pv_max": 7, "atk": 4, "def": 0, "chance": 1},
    "Josiane, voleuse retraitée": {"pv_max": 8, "atk": 2, "def": 1, "chance": 5},
}
AMELIORATIONS = [("+2 PV max", "pv_max", 2), ("+1 attaque", "atk", 1),
                 ("+1 défense", "def", 1), ("+1 chance", "chance", 1)]
PLURIELS = {"gobelin": "gobelins", "gelee": "gelées", "squelette": "squelettes", "boss": "boss"}
VERBES_FUTUR = ["frapperont", "chargeront", "insulteront", "dormiront"]

REGLES = """
COMMENT JOUER
Tape le numéro de ton choix, puis Entrée.

LE BUT : traverser le royaume et vaincre le boss. Tu vas mourir, souvent. À chaque mort, ton héros
gagne des âmes (1, plus 1 par zone visitée, plus 2 par mob vaincu, plus 10 si tu gagnes) : dépense-les
pour améliorer ses stats, puis repars.

LES STATS : PV = points de vie. ATK = dégâts de tes attaques. DEF = réduit les dégâts reçus.
CHANCE = coups critiques (dégâts ×2) et fuite plus facile.

EN EXPLORATION : « Aller à » suit les routes. Chaque zone a deux actions spéciales (mettre le feu à
la taverne...) qui changent la carte : les mobs patrouillent ailleurs, le boss peut même déménager.
Se reposer au village remet tous tes PV ; ailleurs, c'est +30 %, mais un mob peut te surprendre.
« Regarder la carte » montre les routes, où traînent les mobs et où se cache le boss.

EN COMBAT, le mob et toi agissez en même temps :
  Attaquer   : dégâts selon ton ATK (×2 si le mob dort, ÷2 s'il t'insulte : tu es vexé)
  Parer      : ta défense est triplée ce tour-ci, et si le mob charge, tu ripostes
  Se soigner : +30 % de tes PV max
  Fuir       : marche souvent (toujours si le mob dort), mais pas toujours
Le mob choisit entre Frapper, Charger (fort mais imprécis), Insulter et Dormir. Ses choix forment une
chaîne de Markov : son dernier coup aide à deviner le suivant, et le jeu te donne l'indice.

CE QUI APPREND PENDANT QUE TU JOUES. La sauvegarde est commune : à plusieurs, passez-vous le clavier.
  - Les mobs s'adaptent à ta façon de combattre (menu Bestiaire).
  - Le Directeur règle la difficulté pour que tu finisses chaque combat à moitié mort.
  - Après 4 expéditions, le menu Styles de jeu dit qui joue comment.
Les noms des mobs et les phrases des PNJ sont inventés par de petits modèles de langue : ne cherche
pas toujours un sens.
"""


def pluriel(n, singulier, pluriel_=None):
    """« 1 mort », « 2 morts », « 0 mort »."""
    return f"{n} {singulier if abs(n) <= 1 else (pluriel_ or singulier + 's')}"


# =============================================================================
# Interfaces : un humain au clavier, ou un bot (tests et simulations)
# =============================================================================
class Console:
    def afficher(self, texte=""):
        print(texte)

    def choisir(self, titre, options, contexte=None):
        print(f"\n{titre}")
        for i, o in enumerate(options, 1):
            print(f"  {i}. {o}")
        while True:
            r = input("> ").strip()
            if r.isdigit() and 1 <= int(r) <= len(options):
                return int(r) - 1
            print(f"Tape un nombre entre 1 et {len(options)}.")


PROFILS = {
    # combat : fréquences de Attaquer, Parer, Se soigner, Fuir
    # evenement : probabilité de tenter un événement ; repos : rentre dormir sous cette fraction de PV ;
    # carte : probabilité de regarder la carte
    "bourrin": {"combat": [0.85, 0.05, 0.10, 0.00], "evenement": 0.4, "repos": 0.5, "carte": 0.0},
    "prudent": {"combat": [0.45, 0.35, 0.15, 0.05], "evenement": 0.6, "repos": 0.7, "carte": 0.1},
    "peureux": {"combat": [0.30, 0.25, 0.10, 0.35], "evenement": 0.2, "repos": 0.8, "carte": 0.25},
}


class Bot:
    """Joue tout seul : combat selon un profil, se dirige vers le boss une fois sur deux."""

    def __init__(self, profil, rng, verbeux=False):
        p = PROFILS[profil]
        self.profil = np.array(p["combat"])
        self.p_evenement, self.seuil_repos, self.p_carte = p["evenement"], p["repos"], p["carte"]
        self.rng = rng
        self.verbeux = verbeux
        self.jeu = None

    def afficher(self, texte=""):
        if self.verbeux:
            print(texte)

    def choisir(self, titre, options, contexte=None):
        if self.verbeux:
            print(f"\n{titre}\n  " + " | ".join(options))
        c = contexte or {}
        if c.get("type") == "marchand":
            return 0 if self.jeu.heros["gold"] >= 3 else 2
        if c.get("type") == "ameliorer":
            return int(self.rng.choice(c["abordables"])) if c["abordables"] else len(options) - 1
        if c.get("type") == "combat":
            h = self.jeu.heros
            if h["pv"] < 0.35 * h["pv_max"] and self.profil[SOIGNER] > 0:
                return SOIGNER
            return int(self.rng.choice(4, p=self.profil))
        if c.get("type") == "exploration":
            codes = c["codes"]
            h = self.jeu.heros
            if h["pv"] < 0.4 * h["pv_max"] and ("potion",) in codes:
                return codes.index(("potion",))
            if ("tresor",) in codes:
                return codes.index(("tresor",))
            if ("marchand",) in codes and h["gold"] >= 3:
                return codes.index(("marchand",))
            if h["pv"] < self.seuil_repos * h["pv_max"]:  # retour au village pour dormir
                if self.jeu.position == VILLAGE:
                    return codes.index(("repos",))
                pas = self.jeu.prochain_pas_vers(VILLAGE)
                if pas is not None:
                    return codes.index(("aller", pas))
            if self.p_carte and self.rng.random() < self.p_carte:
                return codes.index(("carte",))
            evts = [i for i, k in enumerate(codes) if k[0] == "evenement"]
            if evts and self.rng.random() < self.p_evenement:
                return int(self.rng.choice(evts))
            cible = self.jeu.prochain_pas_vers(self.jeu.monde.boss)
            if cible is not None and self.rng.random() < 0.6:
                return codes.index(("aller", cible))
            allers = [i for i, k in enumerate(codes) if k[0] == "aller"]
            return int(self.rng.choice(allers))
        return int(self.rng.integers(len(options)))


# =============================================================================
# Le jeu
# =============================================================================
class Jeu:
    def __init__(self, interface, graine=None, fichier=DOSSIER / "sauvegarde.json", apprentissage=True):
        self.ui = interface
        self.apprentissage = apprentissage  # False : mobs et Directeur figés (simulations rapides)
        self.rng = np.random.default_rng(graine)
        self.fichier = Path(fichier)
        self.noms = {"monstres": GenerateurMobs(corpus.NOMS_MONSTRES, self.rng),
                     "fromages": GenerateurMobs(corpus.NOMS_FROMAGES, self.rng)}
        self.dialogue = ModeleDialogue(corpus.PHRASES_EPIQUES, corpus.PHRASES_NOTICE)
        self.insultes = ModeleDialogue(corpus.PHRASES_INSULTES, corpus.PHRASES_EPIQUES)
        self.charger()

    # --- sauvegarde -------------------------------------------------------------
    def charger(self):
        s = json.loads(self.fichier.read_text(encoding="utf-8")) if self.fichier.exists() else {}
        self.roster = s.get("roster", {nom: dict(st, ames=0, morts=0, victoires=0)
                                       for nom, st in PERSONNAGES.items()})
        self.cerveaux = {e: Cerveau(e, **s.get("cerveaux", {}).get(e, {})) for e in ESPECES}
        self.directeur = Directeur(**s.get("directeur", {}))
        self.journal = s.get("journal", [])

    def sauver(self):
        s = {"roster": self.roster,
             "cerveaux": {e: c.vers_json() for e, c in self.cerveaux.items()},
             "directeur": self.directeur.vers_json(),
             "journal": self.journal}
        self.fichier.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")

    # --- menu principal -----------------------------------------------------------
    def menu(self):
        self.ui.afficher(TITRE)
        if not self.journal:
            self.ui.afficher("Première partie ? Commence par « Comment jouer » (tape 2, puis Entrée).")
        while True:
            c = self.ui.choisir("Que faire ?", ["Partir à l'aventure", "Comment jouer",
                                                "Bestiaire (ce que les mobs ont appris)",
                                                "Le Directeur (difficulté)", "Styles de jeu des héros (SVD)",
                                                "Effacer la sauvegarde", "Quitter"])
            if c == 0:
                noms = list(self.roster)
                lignes = [f"{n}  —  PV {p['pv_max']}, ATK {p['atk']}, DEF {p['def']}, CHANCE {p['chance']}"
                          f"  ({pluriel(p['morts'], 'mort')}, {pluriel(p['victoires'], 'victoire')}"
                          + (f", {pluriel(p['ames'], 'âme')} en réserve" if p['ames'] else "") + ")"
                          for n, p in self.roster.items()]
                self.expedition(noms[self.ui.choisir("Qui part ?", lignes)])
            elif c == 1:
                self.ui.afficher(REGLES)
            elif c == 2:
                self.ui.afficher(self.bestiaire())
            elif c == 3:
                self.ui.afficher(self.infos_directeur())
            elif c == 4:
                self.ui.afficher(rapport_styles(self.journal))
            elif c == 5:
                if self.ui.choisir("Vraiment tout effacer ?", ["Non", "Oui"]) == 1:
                    self.fichier.unlink(missing_ok=True)
                    self.charger()
                    self.ui.afficher("Sauvegarde effacée. Les mobs ont tout oublié.")
            else:
                return

    # --- une expédition ---------------------------------------------------------
    def expedition(self, nom):
        perso = self.roster[nom]
        self.nom = nom
        self.heros = {k: perso[k] for k in ("pv_max", "atk", "def", "chance")}
        self.heros.update(pv=self.heros["pv_max"], potions=1, gold=0)
        self.monde = Monde()
        self.position = VILLAGE
        self.visitees, self.tues, self.tresor_pris = {VILLAGE}, 0, False
        self.deja_parle = {VILLAGE}
        self.compteurs = Counter()  # habitudes du joueur, pour l'analyse des styles
        ui = self.ui
        ui.afficher(f"\n{'=' * 70}\n{nom} quitte {ZONES[VILLAGE]}. Personne ne l'applaudit.")
        ui.afficher(f"Le chef du village te dit : « {self.dialogue.generer(self.rng, PNJ[VILLAGE][1])} »")
        ui.afficher(f"Rumeur : le boss vit à « {ZONES[self.monde.boss]} » (c'est l'endroit le plus important "
                    f"du royaume, selon PageRank).")
        ui.afficher("Ton but : le vaincre. Si tu meurs, tu gagneras des âmes pour améliorer ton héros.")
        for k in range(MAX_ACTIONS):
            if k == MAX_ACTIONS - 10:
                ui.afficher(f"\n{nom} commence à s'ennuyer : plus que 10 actions avant de mourir d'ennui.")
            issue = self.tour()
            if issue in ("mort", "victoire"):
                break
        else:
            issue = "ennui"
            ui.afficher(f"\n{nom} erre depuis trop longtemps et meurt d'ennui. C'est triste, mais c'est la vie.")
        self.fin(issue)

    def tour(self):
        z, h, m, ui = self.position, self.heros, self.monde, self.ui
        ui.afficher(f"\n--- {ZONES[z]} ---   PV {h['pv']:.0f}/{h['pv_max']}  ATK {h['atk']}  DEF {h['def']}  "
                    f"or {h['gold']}  potions {h['potions']}")
        options, codes = [], []
        if z == m.marchand:
            options.append("Parler au marchand"); codes.append(("marchand",))
        if z == m.tresor and not self.tresor_pris:
            options.append("Fouiller les environs (personne ne vient jamais ici...)"); codes.append(("tresor",))
        if z not in m.evenements_faits:
            for k, (texte, _) in enumerate(EVENEMENTS[z]):
                options.append(texte); codes.append(("evenement", k))
        for v in m.voisins(z):
            options.append(f"Aller à : {ZONES[v]} (zone {v + 1})"); codes.append(("aller", v))
        if h["potions"]:
            options.append(f"Boire une potion (+60 % des PV ; il t'en reste {h['potions']})"); codes.append(("potion",))
        options.append("Se reposer" + (" (tous les PV, sans risque au village)" if z == VILLAGE
                                       else " (+30 % des PV, mais un mob peut surgir)"))
        codes.append(("repos",))
        options.append("Regarder la carte"); codes.append(("carte",))

        code = codes[ui.choisir("Que fais-tu ?", options, {"type": "exploration", "codes": codes})]
        self.compteurs[code[0]] += 1

        if code[0] == "aller":
            return self.deplacer(code[1])
        if code[0] == "evenement":
            return self.evenement(code[1])
        if code[0] == "potion":
            h["potions"] -= 1
            h["pv"] = min(h["pv_max"], h["pv"] + 0.6 * h["pv_max"])
            ui.afficher("Glou glou. Ça a un goût de fromage, mais ça soigne.")
        elif code[0] == "repos":
            if z == VILLAGE:
                h["pv"] = h["pv_max"]
                ui.afficher("Tu dors chez le chef du village. Il ronfle. PV au maximum.")
            else:
                h["pv"] = min(h["pv_max"], h["pv"] + 0.3 * h["pv_max"])
                ui.afficher("Tu fais une sieste dans l'herbe...")
                if self.rng.random() < m.proba_rencontre(z):
                    ui.afficher("...et quelque chose te réveille.")
                    return self.combat(*MOBS_DE_ZONE[z])
        elif code[0] == "carte":
            reperes = {m.boss: "[BOSS]", m.marchand: "[marchand]"}
            ui.afficher(m.dessin(z, reperes))
            ui.afficher("Routes : numéros des zones où l'on peut aller.\n"
                        "Danger (π) : où traînent les patrouilles de mobs (distribution stationnaire) ; "
                        "barre longue = attaques fréquentes.\n"
                        "Importance (PR) : PageRank des routes ; le boss s'installe dans la zone la plus "
                        "importante, loin du village.\n"
                        "Perdu ? : en voyageant, tu te perds une fois sur dix. Nombre moyen de pas avant de "
                        f"tomber par hasard sur le boss (Gauss-Seidel, {m.iterations_temps} itérations).")
        elif code[0] == "marchand":
            self.marchand()
        elif code[0] == "tresor":
            self.tresor_pris = True
            h["pv_max"] += 3; h["atk"] += 1; h["pv"] += 3; h["gold"] += 5
            ui.afficher("Sous un caillou : un trésor ! +3 PV max, +1 ATK, +5 or. Les mobs ne passent jamais ici, "
                        "c'est la zone où leur distribution stationnaire est la plus faible.")
        return None

    def deplacer(self, cible):
        ui, m = self.ui, self.monde
        if self.rng.random() < 0.1:
            perdu = m.se_perdre(self.position, self.rng)
            ui.afficher("Tu suis un papillon et tu te perds."
                        + (" Tu tournes en rond." if perdu == self.position else f" Tu arrives à {ZONES[perdu]}.")
                        + (f" Le GPS du mage stagiaire calcule : en errant ainsi, tu tomberas sur le boss dans "
                           f"{m.temps_boss[perdu]:.0f} pas en moyenne." if perdu != m.boss else ""))
            cible = perdu
        self.position = cible
        self.visitees.add(cible)
        if cible not in self.deja_parle:
            self.deja_parle.add(cible)
            qui, lam = PNJ[cible]
            ui.afficher(f"{qui.capitalize()} te dit : « {self.dialogue.generer(self.rng, lam)} »")
        if cible == m.boss:
            ui.afficher("\nL'air sent le soufre et le fromage. C'est l'antre du boss.")
            return self.combat("boss", 3, boss=True)
        if self.rng.random() < m.proba_rencontre(cible):
            return self.combat(*MOBS_DE_ZONE[cible])
        return None

    def evenement(self, k):
        m, h, ui = self.monde, self.heros, self.ui
        texte, effets = EVENEMENTS[self.position][k]
        m.evenements_faits.add(self.position)
        avant_pi = m.pi.copy()
        pour_heros, demenagement = m.appliquer(effets)
        ui.afficher(f"Tu choisis : {texte.lower()}.")
        gains = []
        for e in pour_heros:
            if e[0] == "or":
                h["gold"] = max(0, h["gold"] + e[1])
                gains.append(f"{e[1]:+d} or")
            elif e[1] == "pv":
                h["pv"] = min(h["pv_max"], h["pv"] + e[2])
                gains.append(f"{e[2]:+d} PV")
            else:
                h[e[1]] += e[2]
                gains.append(f"{e[2]:+d} {e[1].upper()}")
        if gains:
            ui.afficher("Pour toi : " + ", ".join(gains).replace("-", "−") + ".")
        z = int(np.argmax(m.pi - avant_pi))
        if m.pi[z] - avant_pi[z] > 0.005:
            ui.afficher(f"Les patrouilles de mobs changent d'habitudes : danger à {ZONES[z]} "
                        f"{100 * avant_pi[z]:.0f} % → {100 * m.pi[z]:.0f} %.")
        if demenagement:
            ui.afficher(f"Le boss a déménagé à « {ZONES[m.boss]} » : c'est désormais le lieu au plus grand PageRank.")
        return None

    def marchand(self):
        h, ui = self.heros, self.ui
        ui.afficher(f"Le marchand : « {self.dialogue.generer(self.rng, 0.05)} »")
        c = ui.choisir(f"Acheter ? (tu as {h['gold']} or)", ["Potion (3 or)", "Pierre à aiguiser, +1 ATK (6 or)", "Rien"], {"type": "marchand"})
        prix = [3, 6, 0][c]
        if c < 2 and h["gold"] >= prix:
            h["gold"] -= prix
            if c == 0:
                h["potions"] += 1
            else:
                h["atk"] += 1
            ui.afficher("Merci de votre achat. Votre avis compte pour nous.")
        elif c < 2:
            ui.afficher("Pas assez d'or. Le marchand soupire très fort.")

    # --- combat -------------------------------------------------------------------
    def combat(self, espece, ordre, boss=False):
        ui, h = self.ui, self.heros
        pv, atk, df, gold, corpus_nom, _ = ESPECES[espece]
        d = self.directeur.difficulte_du_combat(self.rng)
        nom, rarete, perp = self.noms[corpus_nom].nom(ordre)
        bonus = {"commun": 1.0, "rare": 1.3, "légendaire": 1.7}[rarete]
        mob = {"pv": max(2, round(pv * d * bonus)), "atk": max(1, round(atk * d * bonus**0.5)), "def": df}
        mob_pv_max = mob["pv"]
        titre = f"{nom} le {NOMS_ESPECES[espece]}" if not boss else f"{nom.upper()}, SEIGNEUR DE {ZONES[self.position].upper()}"
        rare = " : plus le nom est improbable, plus le mob est fort" if rarete != "commun" else ""
        ui.afficher(f"\n⚔  {titre} apparaît !  PV {mob['pv']}, ATK {mob['atk']}.\n"
                    f"   Nom {rarete} (perplexité {perp:.1f}){rare}. Difficulté choisie par le Directeur : ×{d:.2f}.")
        cerveau = self.cerveaux[espece]
        prec, issue, pv_debut = None, None, h["pv"]
        while issue is None:
            a_mob = cerveau.action(prec, self.rng)
            indice = ""
            if prec is not None:
                suite = int(np.argmax(cerveau.P[prec]))
                indice = (f"\nSon dernier coup : {ACTIONS_MOB[prec].lower()}. Après ce coup, il choisit le plus "
                          f"souvent « {ACTIONS_MOB[suite].lower()} » ({100 * cerveau.P[prec, suite]:.0f} %).")
            a_h = ui.choisir(f"{nom} : {mob['pv']:.0f}/{mob_pv_max} PV. Toi : {h['pv']:.0f}/{h['pv_max']} PV.{indice}",
                             self.actions_combat(mob), {"type": "combat"})
            cerveau.observer(a_h)
            self.compteurs[ACTIONS_HEROS[a_h]] += 1
            dh, dm, soin, fuite = resoudre(a_mob, a_h, mob, h, self.rng)
            ui.afficher(self.narration(nom, a_mob, a_h, dh, dm, soin, fuite))
            h["pv"] = min(h["pv_max"], h["pv"] - dh + soin)
            mob["pv"] -= dm
            if mob["pv"] <= 0:
                issue = "victoire" if boss else "gagne"
            elif h["pv"] <= 0:
                issue = "mort"
            elif fuite:
                issue = "fuite"
            prec = a_mob

        # --- apprentissage : les mobs s'adaptent, le Directeur règle la difficulté ---
        lecon = ""
        if self.apprentissage:
            avant = cerveau.pi
            cerveau.apprendre(matrice_gains(mob, h))
            apres = cerveau.pi
            k = int(np.argmax(apres - avant))
            if apres[k] - avant[k] > 0.02:
                lecon = (f"(Les {PLURIELS[espece]} ont étudié ton style : ils {VERBES_FUTUR[k]} désormais "
                         f"{100 * apres[k]:.0f} % du temps, contre {100 * avant[k]:.0f} % avant.)")
            self.directeur.enregistrer(d, float(np.clip(h["pv"] / pv_debut, 0, 1)))

        if issue == "mort":
            ui.afficher(f"\n{self.nom} est mort(e), vaincu(e) par {nom}. Ci-gît un héros aux stats nulles.")
        elif issue == "fuite":
            ui.afficher("Tu prends la fuite avec beaucoup de dignité.")
        else:
            self.tues += 1
            h["gold"] += gold
            ui.afficher(f"{nom} est vaincu ! +{gold} or.")
            if issue == "victoire":
                ui.afficher(f"\n★ VICTOIRE ★ Le royaume est sauvé. Le chef du village te donne une médaille en carton.")
        if lecon:
            ui.afficher(lecon)
        if issue == "victoire":
            return "victoire"
        return "mort" if issue == "mort" else None

    def actions_combat(self, mob):
        """Les 4 actions du héros, avec leur effet chiffré pour ce combat."""
        h = self.heros
        degats = max(1, int(h["atk"] * reduction(mob["def"]) + 0.5))
        fuite = 100 * min(0.9, 0.35 + 0.05 * h["chance"])
        return [f"Attaquer (~{degats} dégâts)", "Parer (défense ×3, riposte s'il charge)",
                f"Se soigner (+{int(0.3 * h['pv_max'] + 0.5)} PV)", f"Fuir ({fuite:.0f} % de réussite)"]

    def narration(self, nom, a_mob, a_h, dh, dm, soin, fuite):
        l = []
        if a_mob == INSULTER:
            l.append(f"{nom} t'insulte : « {self.insultes.generer(self.rng, 0.9)} »")
        elif a_mob == DORMIR:
            l.append(f"{nom} s'endort en plein combat. Zzz.")
        elif a_mob == CHARGER:
            l.append(f"{nom} charge !" + (f" Tu perds {dh:.0f} PV." if dh else " Raté."))
        elif a_mob == FRAPPER:
            l.append(f"{nom} frappe." + (f" Tu perds {dh:.0f} PV." if dh else " Ça ne fait rien."))
        if a_h == ATTAQUER:
            vexe = " Vexé(e), tu frappes mollement :" if a_mob == INSULTER else ""
            l.append(f"Tu attaques.{vexe} {dm:.0f} dégât{'s' if dm > 1 else ''}.")
        elif a_h == PARER:
            l.append("Tu pares." + (f" Riposte : {dm:.0f} dégâts !" if dm else ""))
        elif a_h == SOIGNER:
            l.append(f"Tu te soignes (+{soin:.0f} PV).")
        elif a_h == FUIR and not fuite:
            l.append("Tu essaies de fuir, mais tu trébuches.")
        return " ".join(l)

    # --- fin d'expédition : on améliore le personnage ----------------------------------
    def fin(self, issue):
        perso = self.roster[self.nom]
        ames = 1 + len(self.visitees) + 2 * self.tues + (10 if issue == "victoire" else 0)
        perso["ames"] += ames
        perso["victoires" if issue == "victoire" else "morts"] += 1
        profil = profil_expedition(self.compteurs)
        self.journal.append({"perso": self.nom, "issue": issue, "zones": len(self.visitees), "tues": self.tues,
                             "difficulte": round(self.directeur.difficulte, 3),
                             "profil": None if profil is None else [round(float(x), 4) for x in profil]})
        detail = (f"1 + {pluriel(len(self.visitees), 'zone visitée', 'zones visitées')}"
                  f" + 2 × {pluriel(self.tues, 'mob vaincu', 'mobs vaincus')}") + (
            " + 10 pour la victoire" if issue == "victoire" else "")
        self.ui.afficher(f"\nTu gagnes {pluriel(ames, 'âme')} ({detail}), {perso['ames']} en tout. "
                         f"Dépense-les pour {self.nom}.")
        while perso["ames"] > 0:
            couts = [self.cout(stat) for _, stat, _ in AMELIORATIONS]
            options = [f"{t} ({k} âme{'s' if k > 1 else ''})" for (t, _, _), k in zip(AMELIORATIONS, couts)]
            abordables = [i for i, k in enumerate(couts) if k <= perso["ames"]]
            stats = f"PV {perso['pv_max']}, ATK {perso['atk']}, DEF {perso['def']}, CHANCE {perso['chance']}"
            c = self.ui.choisir(f"Améliorer {self.nom} ({stats}) ? Il te reste {perso['ames']} âme"
                                f"{'s' if perso['ames'] > 1 else ''}.", options + ["Garder le reste pour plus tard"],
                                {"type": "ameliorer", "abordables": abordables})
            if c == len(AMELIORATIONS):
                break
            if c not in abordables:
                self.ui.afficher("Pas assez d'âmes.")
                continue
            _, stat, delta = AMELIORATIONS[c]
            perso[stat] += delta
            perso["ames"] -= couts[c]
        self.sauver()

    def cout(self, stat):
        """Chaque amélioration coûte un peu plus cher que la précédente."""
        deja = self.roster[self.nom][stat] - PERSONNAGES[self.nom][stat]
        pas = dict((st, d) for _, st, d in AMELIORATIONS)[stat]
        return 1 + deja // pas

    # --- utilitaires ------------------------------------------------------------------
    def prochain_pas_vers(self, cible):
        """Plus court chemin (parcours en largeur) dans le graphe des routes."""
        m, depart = self.monde, self.position
        parent, file = {depart: None}, deque([depart])
        while file:
            u = file.popleft()
            if u == cible:
                while parent[u] != depart and parent[u] is not None:
                    u = parent[u]
                return u if u != depart else None
            for v in m.voisins(u):
                if v not in parent:
                    parent[v] = u
                    file.append(v)
        return None

    def bestiaire(self):
        l = ["\nBESTIAIRE — ce que chaque espèce a appris (distribution stationnaire de sa chaîne d'actions)"]
        for e, c in self.cerveaux.items():
            l.append(f"\n{NOMS_ESPECES[e]} : {c.resume()}")
            l.append("  matrice de transition (ligne = son coup précédent, colonne = son coup suivant) :")
            l.append(f"    {'':<9}" + "".join(f"{a:>9}" for a in ACTIONS_MOB))
            for i, ligne in enumerate(c.P):
                l.append(f"    {ACTIONS_MOB[i]:<9}" + "".join(f"{p:9.2f}" for p in ligne))
        q = self.cerveaux["gobelin"].q
        l.append("\nCe que les mobs ont retenu de vos combats (fréquence de vos actions) : " + ", ".join(f"{a} {100 * p:.0f} %" for a, p in zip(ACTIONS_HEROS, q)))
        l.append(rapport_bestiaire(self.cerveaux))
        return "\n".join(l)

    def infos_directeur(self):
        dr = self.directeur
        a, b = dr.params
        return (f"\nLE DIRECTEUR — difficulté actuelle : {dr.difficulte:.2f}\n"
                f"Modèle appris : fraction de PV conservée ≈ σ({a:.2f} − {b:.2f}·d), "
                f"sur {len(dr.historique)} combats.\n"
                f"Il veut que tu finisses chaque combat avec {100 * CIBLE:.0f} % des PV que tu avais en "
                f"l'entamant : à moitié mort, mais pas complètement.\n"
                f"En clair : la difficulté multiplie les PV et l'ATK des mobs. Si tu finis tes combats en pleine "
                f"forme, elle monte ; si tu y laisses trop de PV, elle baisse.")


TITRE = r"""
 _____                         _                _      ___                     _
|_   _|  ___  _ __  _ __ ___  (_) _ __    __ _ | |    / _ \  _   _   ___  ___ | |_
  | |   / _ \| '__|| '_ ` _ \ | || '_ \  / _` || |   | | | || | | | / _ \/ __|| __|
  | |  |  __/| |   | | | | | || || | | || (_| || |   | |_| || |_| ||  __/\__ \| |_
  |_|   \___||_|   |_| |_| |_||_||_| |_| \__,_||_|    \__\_\ \__,_| \___||___/ \__|
                               Un RPG en mode texte

À chaque menu, tape le numéro de ton choix puis Entrée.
"""


def simuler(n, profil="bourrin", graine=0, fichier=None, verbeux=False, apprentissage=True, jeu=None):
    """Joue n expéditions automatiques (personnage tiré au hasard) ; renvoie le jeu.

    Avec jeu=..., continue dans une partie existante (par exemple avec un autre profil de joueur)."""
    rng = np.random.default_rng(graine)
    bot = Bot(profil, rng, verbeux)
    if jeu is None:
        jeu = Jeu(bot, graine=graine, fichier=fichier or DOSSIER / "sauvegarde_simulation.json",
                  apprentissage=apprentissage)
    jeu.ui = bot
    bot.jeu = jeu
    for _ in range(n):
        jeu.expedition(list(jeu.roster)[int(rng.integers(len(jeu.roster)))])
    return jeu


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--auto", type=int, metavar="N", help="jouer N expéditions automatiquement")
    p.add_argument("--profil", default="bourrin", choices=PROFILS)
    p.add_argument("--graine", type=int, default=None)
    p.add_argument("--verbeux", action="store_true")
    args = p.parse_args()
    if args.auto:
        j = simuler(args.auto, args.profil, args.graine or 0, verbeux=args.verbeux)
        for i, e in enumerate(j.journal[-args.auto:], 1):
            print(f"Expédition {i:>3} : {e['perso']:<28} {e['issue']:<9} {pluriel(e['zones'], 'zone')}, "
                  f"{pluriel(e['tues'], 'mob vaincu', 'mobs vaincus')}, difficulté {e['difficulte']:.2f}")
        print(j.bestiaire())
        print(j.infos_directeur())
        print(rapport_styles(j.journal))
    else:
        try:
            Jeu(Console(), graine=args.graine).menu()
        except (EOFError, KeyboardInterrupt):
            print("\nÀ bientôt. (L'expédition en cours n'est pas sauvegardée.)")
