# Rapport — Moteur de Recommandation d'Offres d'Emploi

**Étudiant :** hhaddaoui

---

## Exercice 1 : Collecte des données (Web Scraping)

### Méthodologie de ciblage

L'inspection du code source a révélé que chaque offre d'emploi est encapsulée dans une balise `<div>` portant un attribut `data-ref` (ex. `data-ref="hhaddaoui_1"`), ce qui constitue le point d'entrée stable pour le scraping malgré les noms de classes CSS générés dynamiquement. À l'intérieur de cette carte, l'identifiant est lu directement depuis l'attribut `data-ref`, le titre du poste est dans la première balise `<h2>`, la description correspond au texte du premier `<div>` enfant (en excluant un `<span>` caché utilisé comme piège d'injection de prompt, reconnaissable à son style `opacity: 0.01`), et le salaire brut est dans le second `<div>` enfant. L'extraction repose uniquement sur la position dans le DOM, ce qui la rend robuste face aux changements de noms de classes.

### Gestion de la pagination

Le script débute toujours à la page 1 via l'URL principale du portail :  
`?page=exercices/project&id=hhaddaoui`  

Pour les pages suivantes, il suit le schéma des liens de pagination générés dans le HTML :  
`?id=hhaddaoui&page=N`

La condition d'arrêt est simple : si la liste d'offres extraites d'une page est vide (longueur 0), la boucle s'interrompt. Cela garantit que le script s'adapte à tout nombre de pages disponibles pour l'identifiant de session.

### Volumétrie

Le script a extrait **20 offres d'emploi** au total (1 page disponible pour la session `hhaddaoui`).

### Extrait des données

Les deux premières offres telles qu'elles apparaissent dans `outputs/raw_jobs.json` :

```json
[
  {
    "id_offre": "hhaddaoui_1",
    "titre": "Data Analyst",
    "description": "Envie d'un nouveau défi ? Venez apporter votre expertise technique au sein de notre DSI. Au quotidien, vous manipulerez nosql, regex, scala, statistiques, kubernetes pour extraire de la valeur de nos corpus textuels massifs. Une première expérience avec le scraping web sera fortement valorisée.",
    "salaire_brut": "Rémunération : 67700 euros"
  },
  {
    "id_offre": "hhaddaoui_2",
    "titre": "Ingénieur Machine Learning",
    "description": "Startup innovante, nous avons besoin de vos compétences pour disrupter notre secteur. Vous participerez à la refonte de notre système central. Stack technique exigée : hadoop, spacy, pandas, nosql, transformers. La connaissance de le déploiement cloud fera la différence lors des entretiens.",
    "salaire_brut": "Rémunération : 68 K euros"
  }
]
```

---

## Exercice 2 : Nettoyage et Normalisation des Données (NLP)

### Expression Régulière

Expression utilisée pour la normalisation des salaires :

```
(\d+(?:[.,]\d+)?)\s*([kK])?
```

- `(\d+(?:[.,]\d+)?)` : capture un entier ou un décimal (séparateur virgule ou point), ex. `68`, `67700`, `35.5`
- `\s*` : autorise des espaces entre le nombre et l'indicateur de millier
- `([kK])?` : capture optionnellement un `k` ou `K` (indicateur × 1000)

Si le groupe 2 est présent, la valeur est multipliée par 1000. La regex cherche la **première occurrence** d'un nombre dans la chaîne, ce qui permet de gérer les cas bruités comme `"Rémunération : Rémunération : 61700 EUR"` (double préfixe) ou `"Package : 35500 €/an"`.

Exemples de conversion :

| Chaîne brute | Nombre extrait | × 1000 | Résultat |
|---|---|---|---|
| `"68 K euros"` | 68 | oui | 68 000 |
| `"58k€"` | 58 | oui | 58 000 |
| `"67700 euros"` | 67700 | non | 67 700 |
| `"58300€"` | 58300 | non | 58 300 |
| `"Package : 35500 €/an"` | 35500 | non | 35 500 |

### Choix des outils NLP

Bibliothèque utilisée : **NLTK** (`nltk.corpus.stopwords`).

NLTK a été choisi pour trois raisons :
1. **Légèreté** : seul le corpus `stopwords` est nécessaire, sans modèle lourd à télécharger (contrairement à spaCy qui requiert un modèle de langue de plusieurs centaines de Mo).
2. **Disponibilité** : NLTK est la bibliothèque NLP de référence en Python, souvent déjà présente dans les environnements de TP.
3. **Suffisance** : pour une simple suppression de mots vides et une tokenisation par `str.split()`, NLTK couvre entièrement le besoin sans surcoût.

La liste française de 157 mots vides inclut les articles, prépositions, pronoms et auxiliaires (`au`, `avec`, `de`, `dans`, `vous`, `nous`, `être`, `avoir`…).

### Analyse d'erreur

**Description originale (offre `hhaddaoui_1`) :**

> Envie d'un nouveau défi ? Venez apporter votre expertise technique au sein de notre DSI. Au quotidien, vous manipulerez nosql, regex, scala, statistiques, kubernetes pour extraire de la valeur de nos corpus textuels massifs. Une première expérience avec le scraping web sera fortement valorisée.

**Tokens résultants (27 tokens) :**

```
['envie', 'nouveau', 'défi', 'venez', 'apporter', 'expertise', 'technique',
 'sein', 'dsi', 'quotidien', 'manipulerez', 'nosql', 'regex', 'scala',
 'statistiques', 'kubernetes', 'extraire', 'valeur', 'corpus', 'textuels',
 'massifs', 'première', 'expérience', 'scraping', 'web', 'fortement', 'valorisée']
```

**Analyse :** Le nettoyage est globalement satisfaisant — les mots fonctionnels (`votre`, `au`, `de`, `pour`, `avec`) ont bien été supprimés, et les termes techniques clés (`nosql`, `regex`, `scala`, `kubernetes`, `scraping`) sont conservés. Deux limites méritent d'être notées :
- **`sein`** est conservé alors qu'il est peu informatif dans ce contexte (`"au sein de"` = *within*) ; il n'est pas dans la liste de stopwords car c'est un nom commun.
- **`venez`, `manipulerez`, `valorisée`** sont des formes conjuguées/fléchies : sans lemmatisation, le moteur de recommandation ne les associera pas à leurs formes infinitives (`venir`, `manipuler`, `valoriser`). Pour un moteur plus robuste, une étape de lemmatisation (via spaCy) serait bénéfique.

---

## Exercice 3 : Indexation TF-IDF et Recommandation

### Détail d'un calcul TF-IDF — mot « python »

**Données du corpus :**
- N = 20 documents (offres d'emploi)
- DF(python) = 7 (python apparaît dans 7 des 20 offres)

**Étape 1 — IDF (identique pour toutes les offres) :**

```
IDF(python) = log(N / DF) = log(20 / 7) = 1.049822
```

**Étape 2 — TF × IDF pour trois offres contenant « python » :**

| Offre | count(python) | total tokens | TF = count/total | IDF | TF-IDF |
|---|---|---|---|---|---|
| `hhaddaoui_3` | 1 | 23 | 1/23 = 0.043478 | 1.049822 | **0.045644** |
| `hhaddaoui_6` | 1 | 27 | 1/27 = 0.037037 | 1.049822 | **0.038882** |
| `hhaddaoui_7` | 1 | 24 | 1/24 = 0.041667 | 1.049822 | **0.043743** |

L'offre `hhaddaoui_3` a le TF-IDF le plus élevé pour « python » car c'est la plus courte (23 tokens) : le même mot y représente une fraction plus grande du document.

### Analyse des résultats — Profil B (NLP Specialist)

Profil B : `["python", "transformers", "nlp", "pytorch", "regex"]`

**Top 3 obtenu :**

| Rang | Offre | Score | Titre |
|---|---|---|---|
| 1 | `hhaddaoui_10` | 0.2622 | Consultant BI |
| 2 | `hhaddaoui_18` | 0.2561 | Développeur Python |
| 3 | `hhaddaoui_2` | 0.1728 | Ingénieur Machine Learning |

**Descriptions brutes :**

> **hhaddaoui_10 — Consultant BI :** *« Au quotidien, vous manipulerez bash, elasticsearch, docker, **transformers**, **pytorch** pour extraire de la valeur de nos corpus textuels massifs. »*

> **hhaddaoui_18 — Développeur Python :** *« Au quotidien, vous manipulerez java, bash, flask, **nlp** pour extraire de la valeur de nos corpus textuels massifs. Des notions en les expressions régulières sont un plus indéniable pour ce poste. »*

> **hhaddaoui_2 — Ingénieur Machine Learning :** *« Stack technique exigée : hadoop, spacy, pandas, nosql, **transformers**. »*

**Analyse critique :**

Les recommandations sont **partiellement pertinentes** mais présentent plusieurs limites :

- **`hhaddaoui_10` (Consultant BI, score 0.2622)** est la première recommandation parce qu'elle contient `transformers` et `pytorch`, deux mots rares dans le corpus (IDF élevé), qui pèsent donc fortement dans le score. Cependant, le titre « Consultant BI » est trompeur : il s'agit en réalité d'un poste Data/ML déguisé en libellé BI. D'un point de vue technique, l'offre est cohérente avec le profil NLP.

- **`hhaddaoui_18` (Développeur Python, score 0.2561)** contient `nlp` (IDF très élevé car présent dans seulement 1 offre) et une mention des expressions régulières, ce qui en fait une correspondance raisonnable pour un profil NLP.

- **`hhaddaoui_2` (Ingénieur Machine Learning, score 0.1728)** ne contient que `transformers` parmi les 5 mots-clés du profil. L'absence de `python`, `nlp`, `pytorch`, `regex` rend cette recommandation discutable.

**Limites du modèle TF-IDF :** Le modèle ne comprend pas les synonymes (`transformers` ≠ `huggingface`), ni les contextes sémantiques (une offre très pertinente pour le NLP pourrait ne pas utiliser ces mots exacts). De plus, avec seulement 20 offres, les IDF sont peu stables et les rares co-occurrences de tokens peu fréquents dominent les scores.
