"""Corpus d'entraînement des modèles de langue (écrits pour le projet).

- NOMS_MONSTRES : noms de créatures de fantasy, pour les gobelins, orcs, squelettes...
- NOMS_FROMAGES : fromages français, pour les gelées (les gelées ont des noms de fromage).
- PHRASES_EPIQUES / PHRASES_NOTICE : deux styles que les PNJ mélangent (interpolation).
- PHRASES_INSULTES : ce que disent les mobs quand ils choisissent l'action « Insulter ».
"""

NOMS_MONSTRES = """
grobulnak urgoth zarkul morgrim threx balgor vorgash skarn drulak gromph
kragmar nazbul orgrim thokk vulgash zogrok brakka grishna moglur ulkar
draknar fezgul horgath kurzak lugbash mardok nurgol oktar ruzgar sharnak
tarbog vrakna yurgoth zulgar bramok crogg dagrul eskar furlok gharn
hrodgar ixtar jorbul kalgor lorgash mukrah norgul orzak pulgrim quarth
rakgor slagnar torvak urzul vexrah wargul xarnok yazbog zoltrak azgrim
bogrul carnak dulgor ezrak fangor gorvash huzgar irkul jarlak korvash
lazgar molgrim narzul obrak prazgul rorgath sulgar tazgrim ulrak vorgul
""".split()

NOMS_FROMAGES = """
camembert roquefort reblochon tomme comte beaufort munster maroilles
livarot epoisses brie cantal salers morbier raclette vacherin chaource
langres coulommiers neufchatel pouligny valencay crottin banon picodon
rocamadour abondance emmental mimolette ossau laguiole fourme gaperon
mothais selles brillat boursault cabecou chabichou pelardon saintnectaire
bleu gruyere mont tamie vieuxlille sablais bethmale cancoillotte
""".split()

PHRASES_EPIQUES = """
le héros lève son épée vers le ciel et jure de vaincre le dragon .
les anciens racontent que le royaume tombera si personne ne se lève .
votre destin est écrit dans les étoiles , voyageur .
la prophétie annonce un élu venu du village le plus humide du royaume .
le dragon dort sous la montagne depuis mille ans .
prenez cette épée , elle a appartenu à mon grand-père .
le roi a promis une récompense à celui qui reviendra vivant .
les ténèbres approchent et la forêt murmure votre nom .
la magie ancienne protège encore ce château en ruines .
vous devez trouver le cristal avant la pleine lune .
le seigneur des ombres attend votre venue dans son donjon .
un vrai héros ne recule jamais devant le danger .
la légende dit que la porte ne s'ouvre qu'au courageux .
les morts se lèvent quand la cloche du cimetière sonne .
le mage a vu votre avenir dans la flamme sacrée .
gardez votre courage , le chemin sera long et dangereux .
votre bras doit être fort et votre cœur doit être pur .
les dieux observent chacun de vos pas .
la bataille finale approche , préparez votre âme .
le trésor du royaume repose sous la tour du mage .
un ancien mal se réveille dans les profondeurs de la mine .
votre quête commence ici , au bord du marais maudit .
les chevaliers du roi ont tous disparu dans la forêt .
le destin du monde repose sur vos épaules .
il faut vaincre le gardien pour ouvrir la porte du donjon .
""".strip().split("\n")

PHRASES_NOTICE = """
insérez la vis a dans le trou b sans forcer .
votre appel est important pour nous , veuillez patienter .
ce produit doit être monté par deux personnes adultes .
avant toute utilisation , lisez attentivement cette notice .
le montage prend environ quarante minutes avec la clé fournie .
votre garantie ne couvre pas les dégâts causés par un dragon .
pour toute réclamation , remplissez le formulaire en trois exemplaires .
vérifiez que toutes les pièces sont présentes avant de commencer .
ne pas utiliser l'épée à proximité d'une source de chaleur .
votre colis sera livré entre huit heures et dix-huit heures .
serrez la vis sans forcer , puis attendez la suite des instructions .
le service client est ouvert du lundi au vendredi .
conservez votre ticket de caisse pendant deux ans .
ce produit n'est pas un jouet , tenir hors de portée des gobelins .
votre satisfaction est notre priorité , merci de votre patience .
en cas de problème , débranchez puis rebranchez le château .
la notice est disponible dans vingt-trois langues sauf la vôtre .
ne jamais plonger le mage dans l'eau , même tiède .
les pièces détachées sont vendues séparément .
votre demande a bien été enregistrée sous le numéro quarante-deux .
pour ouvrir la porte , tournez la poignée dans le sens des aiguilles .
il faut une clé allen de six millimètres pour monter le donjon .
le cristal est fourni sans piles .
veuillez noter votre expérience sur une échelle de un à dix .
votre héros doit être assemblé sur une surface plane et sèche .
""".strip().split("\n")

PHRASES_INSULTES = """
ta mère était un slime et ton père sentait le marais .
tu tiens ton épée comme une cuillère à soupe .
même un rat de taverne frappe plus fort que toi .
ton armure est en carton et ton courage aussi .
je suis déçu , je m'attendais à un vrai héros .
tu sens le fromage tiède et la défaite .
ma grand-mère se bat mieux que toi , et elle est morte .
ton niveau est si bas qu'il touche le sol .
retourne au village , ta maman t'appelle .
tes statistiques me font pitié .
tu es le héros le plus mou du royaume .
même le dragon a ri en lisant ta fiche de personnage .
je t'ai vu mourir trois fois aujourd'hui , et tu reviens encore .
ton épée est rouillée et ton humour aussi .
tu cours comme un gobelin en pantoufles .
""".strip().split("\n")
