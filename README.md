# Calcul des indices de convection depuis les sorties MRCC6-GEM5

Ce dépôt contient la méthode et les scripts utilisés pour calculer le CAPE
et une série d'indices de convection à partir des sorties horaires du modèle
MRCC6-GEM5 (résolution 2.5 km, grille rotée, niveaux hybrides), en parallèle
sur le cluster Narval (Calcul Canada / Digital Research Alliance).

Licence : [MIT](LICENSE).

## Fichiers fournis

| Fichier | Rôle |
|---|---|
| `calc_indices_ucd_mpi.py` | Script principal : calcule CAPE et les indices via MetPy, en MPI |
| `submit_edt_days.sh` | Script de soumission SLURM (une journée EDT = un job) |
| `run_indices_local.sh` | Variante pour lancer manuellement dans une session interactive (`salloc`) |

---

## 1. Contexte et structure des données

### 1.1 Fichiers RPN en entrée

Chaque pas de temps horaire du modèle produit deux fichiers standard RPN :

- **`dm`** : contient les variables sur niveaux hybrides
  - `TT` (température, °C), `TD` (point de rosée, °C), `HU` (humidité spécifique)
  - `U`, `V` (composantes du vent, m/s) — sur une grille verticale légèrement
    différente de `TT`/`TD` (level3 vs level2 selon la configuration RPN)
  - `P0` (pression de surface, hPa) et `pref` (pression de référence, hPa,
    scalaire)
- **`pm`** : contient les champs de surface et cumulés
  - `PR` (précipitation totale), `AE` (précipitation stratiforme) — en m/s,
    moyennées sur l'heure précédente
  - `FDRE`, `FDF1`, `FDF2` (densité de foudre instantanée, coups/m²/s)
  - `FDAC`, `FDF7`, `FDF8` (densité de foudre cumulée/dt, coups/m²/s)

Convention de nommage des fichiers horaires :

```
dm<reftime>_<validite>.<HH>h    ex. dm2022090100_20230601.05h
pm<reftime>_<validite>.<HH>h
```

où `<HH>h` est l'heure de validité UTC. **Le fichier `.00h` du 1er jour d'un
mois se trouve dans le répertoire du mois précédent**, car il représente le
cumul `[23h veille → 00h]` calculé lors de la simulation du mois précédent.

### 1.2 Niveaux hybrides GEM5 (sigma-ln)

Les niveaux verticaux ne sont pas des niveaux de pression fixes, mais des
niveaux hybrides qui suivent le relief près du sol et deviennent isobares en
altitude. La pression réelle à chaque niveau se calcule à partir des
coefficients `a` et `b` fournis dans le fichier (`a_2`, `b_2` pour `TT`/`TD` ;
`a_3`, `b_3` pour `U`/`V`) :

```
p(niveau k)  =  exp( a[k]  +  b[k] * log(P0 / pref) )  /  100.0      [hPa]
```

- `P0` est en hPa (pas en Pa) dans les fichiers ucd 2.5 km
- `pref` vaut 1000 hPa
- Le niveau `0` correspond au sommet du modèle (~25 hPa)
- Le dernier niveau correspond à la surface (≈ P0)
- Les niveaux sont physiquement valides du sommet à la surface : **aucun
  filtre de valeur sentinelle n'est nécessaire** dans les simulations 2.5 km
  (contrairement à d'anciennes versions du modèle où les niveaux sous la
  topographie étaient masqués par une température très froide).

### 1.3 Convention attendue par MetPy

MetPy (`surface_based_cape_cin`, `parcel_profile`, etc.) attend un profil
vertical **trié de la pression la plus forte (surface) vers la plus faible
(sommet)**. Comme les niveaux hybrides sont ordonnés sommet→surface, il suffit
d'inverser l'ordre du tableau (`profil[::-1]`) — **jamais** un tri
(`np.argsort`), qui pourrait permuter deux niveaux consécutifs très proches en
pression (inversions, couches limites) et casser la continuité verticale
attendue par les routines d'intégration de MetPy.

---

## 2. Méthode de calcul du CAPE et des indices

### 2.1 Construction du profil par colonne

Pour chaque point de grille (colonne verticale) :

1. Extraire `TT`, `TD` sur tous les niveaux hybrides `level2`, convertir en
   Kelvin.
2. Calculer la pression de chaque niveau avec la formule sigma-ln ci-dessus.
3. Inverser l'ordre (`[::-1]`) pour obtenir un profil décroissant en pression
   (surface en premier).
4. Passer le triplet `(pression, température, point de rosée)` à MetPy.

### 2.2 Indices calculés

Tous les indices sont calculés avec **MetPy** (`metpy.calc`), en utilisant le
profil complet des niveaux hybrides (aucune réduction préalable à quelques
niveaux isobares) :

| Indice | Fonction MetPy | Parcelle |
|---|---|---|
| CAPE / CIN (alias de SB) | `surface_based_cape_cin` | Surface |
| CAPE_SB / CIN_SB | `surface_based_cape_cin` | Surface |
| CAPE_MU / CIN_MU | `most_unstable_cape_cin` | Parcelle la plus instable |
| CAPE_ML / CIN_ML | `mixed_layer_cape_cin` | Couche mélangée (100 hPa, défaut MetPy) |
| DCAPE | `downdraft_cape` | — |
| LI | `lifted_index` | Réutilise le profil de parcelle SB |
| SI | `showalter_index` | Interpolé à 850/500 hPa |
| KI | `k_index` | Interpolé à 850/700/500 hPa |
| TT, VT, CT | `total_totals_index`, `vertical_totals`, `cross_totals` | Interpolés à 850/500 hPa |
| SWEAT | `sweat_index` | + vent interpolé à 850/500 hPa (`U`, `V` sur `level3`) |
| PW | `precipitable_water` | Profil complet |
| GDI | `galvez_davison_index` | Nécessite `mixing_ratio` (calculé via `saturation_vapor_pressure(Td)` + `mixing_ratio`, car `mixing_ratio_from_dewpoint` n'existe pas dans MetPy) |

Pour les indices nécessitant des niveaux isobares précis (SI, KI, TT, VT, CT,
SWEAT), on interpole **log-linéairement** en pression depuis le profil hybride
complet — on ne relit pas de niveaux isobares séparés.

**Points d'attention retenus lors du développement** (à connaître si vous
adaptez le script) :

- `downdraft_cape` retourne un **tuple** `(dcape, pression_profil,
  temp_profil)` — il faut prendre `[0]`.
- `precipitable_water` retourne en **mm**, ce qui est numériquement identique
  à kg/m² (1 mm d'eau = 1 kg/m²) — pas de conversion supplémentaire nécessaire.
- Les colonnes atmosphériques stables (sans LFC) donnent un **NaN** pour
  CAPE/CIN dans MetPy : on les remplace par `0` après coup
  (`np.nan_to_num`), sans quoi les produits (CAPE × précipitation) se
  propagent en NaN.

### 2.3 Précipitations et produits CAPE × précipitation

`PC` (précipitation convective) n'est pas fournie directement par GEM : on la
reconstruit comme `PR - AE` (précipitation totale moins stratiforme), les deux
étant des **taux moyens sur l'heure précédente en m/s** :

```
PC [kg/m²] = max( (PR - AE) * 3600 * 1000 , 0 )
```

Les variables cumulées internes de GEM (`FDAC`, `FDF7`, `FDF8`) suivent la
même logique : ce sont des débits divisés par le pas de temps de sortie, à
multiplier par 3600 pour revenir à une quantité horaire.

On calcule ensuite des produits utilisés comme proxys d'activité orageuse
(inspirés de la littérature sur les indices composites foudre/CAPE) :

```
CAPE_SB × PC,  CAPE_MU × PC,  CAPE_ML × PC
CAPE_SB × PR,  CAPE_MU × PR,  CAPE_ML × PR
```

### 2.4 27 variables de sortie

`CAPE, CIN, CAPE_SB, CIN_SB, CAPE_MU, CIN_MU, CAPE_ML, CIN_ML, DCAPE, LI, SI,
KI, TT, VT, CT, SWEAT, PW, GDI, PC, CAPExPC, CAPE_SBxPC, CAPE_MUxPC,
CAPE_MLxPC, CAPExPR, CAPE_SBxPR, CAPE_MUxPR, CAPE_MLxPR`

---

## 3. Parallélisation MPI

Le calcul MetPy colonne par colonne est coûteux (~13 indices par point de
grille), et une grille 2.5 km représente ~1,4 million de colonnes par pas de
temps. Le script utilise **mpi4py** pour distribuer les colonnes entre
plusieurs centaines à quelques milliers de rangs (ranks).

### 3.1 Architecture retenue

```
Rang 0                                Rangs 1..N
──────────────────────────────────    ──────────────────────────
Ouvre le fichier dm (une fois)
Lit TT, TD, U, V (tous niveaux)
Calcule P(niveau) pour tous les
  niveaux (formule sigma-ln)
Empile [TT|TD|P2|U|V|P3] par rang
  et envoie via Send (1 envoi/rang) ──→  Reçoit via Recv (1 réception)
                                          Calcule les 17 indices MetPy
                                          sur sa tranche de colonnes
Reçoit les résultats via Recv        ←── Envoie via Send (1 envoi)
  (dans l'ordre des rangs)
Écrit le pas de temps courant dans
  le netCDF (streaming, un fichier
  ouvert pour toute la période)
```

**Pourquoi pas `Scatterv`/`Gatherv` (opérations collectives) ?** Une première
version utilisait `Scatterv` niveau par niveau (~400 appels collectifs par
fichier horaire). Avec plus de 1000 rangs et un temps de calcul inégal d'une
colonne à l'autre (une colonne convective demande plus d'itérations MetPy
qu'une colonne stable), un rang en retard fait expirer le timeout PMIx du
scheduler (`collective timeout`) et interrompt tout le job. En remplaçant les
opérations collectives par des **`Send`/`Recv` point-à-point** (un seul envoi
groupé par rang, au lieu de 400 petits envois synchronisés), chaque rang
avance à son propre rythme et le job ne dépend plus d'une synchronisation
stricte entre tous les rangs à chaque niveau vertical.

### 3.2 Écriture en continu (streaming)

Le fichier netCDF de sortie est ouvert **une seule fois** au début du job
(`netCDF4.Dataset`, dimension `time` illimitée) et chaque pas de temps est
écrit et synchronisé sur disque (`.sync()`) dès qu'il est prêt, puis les
tableaux correspondants sont supprimés de la mémoire (`del`). Cela évite
d'accumuler 24 pas de temps × 27 variables en mémoire sur le rang 0 avant
l'écriture finale, ce qui provoquait des erreurs *out-of-memory* dans les
premières versions du script.

### 3.3 Mémoire par rang

| Rôle | Contenu | Mémoire typique |
|---|---|---|
| Rang 0 | Lecture complète d'un fichier dm + préparation des envois | ≈ 1 à 1,5 Go |
| Rangs 1..N | Profil reçu (2 × 67 niveaux + 3 × 67 niveaux) × colonnes locales | Quelques Mo à ~200 Mo selon le nombre de rangs |

`--mem-per-cpu=3900M` s'est avéré être une valeur sûre et disponible
rapidement sur Narval (moins de mémoire demandée par job = plus de nœuds
partiels accessibles, voir §4.3).

---

## 4. Utilisation sur Narval

### 4.1 Modules et environnement

```bash
module purge
module load StdEnv/2023 gcc/12.3 arrow/23.0.1 rpncomm python/3.13.2 \
    scipy-stack/2026a ipykernel/2026a openmpi/4.1.5 mpi4py \
    geos proj netcdf qt/5.15.11
source ~/ENV/konsEnv/bin/activate   # adapter le chemin de votre environnement
```

L'environnement doit contenir : `numpy`, `xarray`, `metpy`, `mpi4py`,
`netCDF4`, un lecteur de fichiers RPN (`fstd2nc`/moteur `fstd` pour xarray).

### 4.2 Soumission d'une journée (recommandé)

Le calcul est organisé par **journée en heure locale EDT** (05h UTC du jour J
à 04h UTC du jour J+1, soit 24 fichiers horaires), car c'est l'unité
climatologique généralement utilisée pour les études de cas convectifs au
Québec. Le script gère automatiquement :

- le passage entre deux répertoires mensuels si la journée chevauche un
  changement de mois,
- le cas particulier du fichier `.00h` du 1er jour d'un mois (situé dans le
  répertoire du mois précédent).

```bash
# Éditer SCRIPT_DIR, BASE et OUT_DIR en tête de submit_edt_days.sh
# selon l'emplacement de vos scripts et de vos données

# Une journée
bash submit_edt_days.sh 20230601

# Plusieurs journées (un job SLURM indépendant par journée)
bash submit_edt_days.sh 20230529 20230530 20230531 20230601 20230602 20230603 20230604

# Changer le nombre de rangs MPI (par défaut 1024)
NTASKS=512 bash submit_edt_days.sh 20230601
```

Chaque journée produit un fichier `INDICES_ucd_EDT<date>.nc` (24 pas de temps
horaires, 27 variables 2D + `lat`/`lon`).

### 4.3 Choix des ressources SLURM

- **`--ntasks`** : le calcul MetPy domine largement le temps de lecture
  (~85–90 % du temps total). Multiplier le nombre de rangs par 4 divise le
  temps de calcul par ~4, jusqu'à ce que le temps de lecture (fixe, ~15 s par
  fichier) devienne le facteur limitant (au-delà de ~2000 rangs pour une
  grille 1060×1330). **1024 rangs** est un bon compromis observé sur Narval
  (~3 min par fichier horaire, soit ~1h15 pour une journée complète).
- **`--mem-per-cpu=3900M`** : suffisant pour tous les rangs, y compris le rang
  0 qui porte la charge de lecture.
- **`--time`** : privilégier un temps ≤ 3h. Le scheduler Slurm de Narval
  alloue les ressources par tranches de temps limite (3h / 12h / 24h / 72h /
  7j, voir la documentation Alliance de Calcul Canada) et le
  *backfilling* profite davantage aux jobs courts : un job de moins de 3h a
  accès à un bassin de nœuds plus large et démarre généralement plus vite
  qu'un job équivalent demandant 4h.

### 4.4 Dépannage rencontré en pratique

| Symptôme | Cause | Solution |
|---|---|---|
| `collective timeout` / `pmixp_coll` | Trop d'opérations MPI collectives (`Scatterv`/`Gatherv`) avec charge de calcul inégale entre rangs | Utiliser la version Send/Recv point-à-point fournie ici |
| `Out Of Memory` sur le rang 0 | Accumulation de tous les pas de temps en mémoire avant écriture | Écriture en continu (streaming) avec `.sync()` + `del` après chaque pas de temps |
| `ModuleNotFoundError: numpy` uniquement dans les workers `srun` | Environnement Python non propagé correctement dans une commande `--wrap` de `sbatch` | Générer un vrai script SLURM temporaire (`cat > fichier.sh << EOF ... EOF` puis `sbatch fichier.sh`) plutôt que `sbatch --wrap="..."` ; utiliser le chemin absolu complet de l'exécutable Python (`/home/.../bin/python`), jamais `~` |
| `execve(): Permission denied` sur le script `.py` | SLURM tente d'exécuter le script Python comme un binaire | Toujours lancer via `srun <chemin_python> script.py`, jamais `srun script.py` |
| Job annulé pour dépassement du temps limite | Sous-estimation du temps avec un faible nombre de rangs | Augmenter `--ntasks` plutôt que `--time` lorsque c'est le calcul (pas la lecture) qui domine |

### 4.5 Débogage interactif (`run_indices_local.sh`)

Pour tester rapidement sur un nœud obtenu en interactif (utile après une
modification du script) :

```bash
salloc --ntasks=64 --mem-per-cpu=3900M --time=02:00:00 --account=<votre_compte>
bash run_indices_local.sh 20230601
```

Ce script vérifie d'abord que l'environnement est bien vu par les rangs
`srun` (test `numpy` explicite) avant de lancer le calcul complet, ce qui
permet de diagnostiquer rapidement un problème d'environnement sans attendre
l'échec du calcul complet.

---

## 5. Adapter le script à une autre simulation

Points à vérifier si vous appliquez ce script à une nouvelle configuration
MRCC6-GEM5 :

1. **Confirmer le nombre de niveaux hybrides** (`level2` pour `TT`/`TD`,
   `level3` pour `U`/`V`) et les noms des coordonnées `a_`/`b_`/`pref` associés
   — ils sont lus automatiquement depuis les attributs du fichier, mais
   vérifiez qu'ils existent bien sous ce nom.
2. **Vérifier les unités de `P0`** : dans les simulations 2.5 km, `P0` est en
   hPa. Si une autre configuration le fournit en Pa, retirer le `/100.0` dans
   la formule de conversion de pression, ou ajouter la conversion appropriée.
3. **Vérifier si un filtre de valeurs sentinelles est nécessaire** : dans
   d'anciennes configurations RPN (par ex. simulations sur grille non
   régionalisée), certains niveaux sous la topographie peuvent être masqués
   par une température artificiellement très froide (< -100 °C). Si c'est le
   cas pour vos données, réintroduire un filtre `TT > 173.15 K` avant de
   construire le profil.
4. **Vérifier la présence de `PR` et `AE`** dans le fichier `pm` pour le
   calcul de `PC`. Si votre configuration fournit directement une variable
   `PC` fiable, vous pouvez la lire telle quelle plutôt que de la reconstruire.
5. **Ajuster `--ntasks`** en fonction de la taille de la grille (le nombre de
   colonnes total = nrlat × nrlon détermine le nombre optimal de rangs).

---

## 6. Références

- MetPy (Unidata) : documentation des fonctions `metpy.calc`
  <https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.html>
- McTaggart-Cowan, R. & Vaillancourt, P. — présentation interne sur le calcul
  du CAPE/ABE dans la paramétrisation convective Kain-Fritsch de GEM (utile
  pour comprendre la différence entre le CAPE interne de GEM, basé sur les
  écarts de température potentielle équivalente, et le CAPE standard basé sur
  les écarts de température virtuelle calculé ici).
- Alliance de Calcul Canada — documentation sur l'ordonnancement des tâches
  (fair-share, partitions par limite de temps, backfilling) :
  <https://docs.alliancecan.ca/wiki/Job_scheduling_policies>
