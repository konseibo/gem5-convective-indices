#!/bin/bash
# run_indices_local.sh
# Lance calc_indices_ucd_mpi.py sur le noeud courant (interactif ou login)
# Usage : bash run_indices_local.sh 20230604

DATE_J=${1:-20230604}

# ─── Modules ─────────────────────────────────────────────────────────────────
module purge
module load StdEnv/2023 gcc/12.3 arrow/23.0.1 rpncomm python/3.13.2 \
    scipy-stack/2026a ipykernel/2026a openmpi/4.1.5 mpi4py \
    geos proj netcdf qt/5.15.11
source ~/ENV/konsEnv/bin/activate

# Vérifier l'environnement du processus principal
python -c "import numpy, metpy, mpi4py; print('Environnement principal OK')" || {
    echo "ERREUR : environnement Python incomplet"
    exit 1
}

# Capturer le chemin absolu du Python actif et exporter PYTHONPATH
# srun peut spawner les workers avec un env différent → on force le même
PYTHON_BIN=$(which python)
echo "Python : ${PYTHON_BIN}"

# Exporter l'environnement complet vers les workers MPI
export PYTHONPATH=$(python -c "import sys; print(':'.join(x for x in sys.path if x))")
export PATH
export LD_LIBRARY_PATH

# Tester que srun voit le bon Python
srun --ntasks=1 --export=ALL ${PYTHON_BIN} -c \
    "import numpy; print('Worker OK: numpy', numpy.__version__)" || {
    echo "ERREUR : les workers srun ne voient pas numpy"
    echo "Essayez : export PYTHONPATH puis relancez"
    exit 1
}

# ─── Chemins ─────────────────────────────────────────────────────────────────
SCRIPT_DIR=/home/konseibo/projects/rrg-gachon/konseibo/CAPE/method3
BASE=/home/konseibo/projects/rrg-gachon/roberge/Output/GEM511/ARRIME/Cascades_CORDEX/CLASSIC/ucd/Samples
OUT_DIR=/home/konseibo/scratch/CAPE/ucd

DATE_J1=$(date -d "${DATE_J} + 1 day" +%Y%m%d)
MONTH_J=$(echo  $DATE_J  | cut -c1-6)
MONTH_J1=$(echo $DATE_J1 | cut -c1-6)
DAY_J1=$(echo   $DATE_J1 | cut -c7-8)
DIR_J=${BASE}/ucd_${MONTH_J}
DIR_J1=${BASE}/ucd_${MONTH_J1}

DM_LIST=""
PM_LIST=""

for HH in 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23; do
    F_DM=$(ls ${DIR_J}/dm*${DATE_J}.${HH}h 2>/dev/null | head -1)
    F_PM=$(ls ${DIR_J}/pm*${DATE_J}.${HH}h 2>/dev/null | head -1)
    [ -n "$F_DM" ] && DM_LIST="$DM_LIST $F_DM"
    [ -n "$F_PM" ] && PM_LIST="$PM_LIST $F_PM"
done

for HH in 00 01 02 03 04; do
    if [ "$HH" = "00" ] && [ "$DAY_J1" = "01" ]; then
        DIR_SEARCH=$DIR_J
    else
        DIR_SEARCH=$DIR_J1
    fi
    F_DM=$(ls ${DIR_SEARCH}/dm*${DATE_J1}.${HH}h 2>/dev/null | head -1)
    F_PM=$(ls ${DIR_SEARCH}/pm*${DATE_J1}.${HH}h 2>/dev/null | head -1)
    [ -n "$F_DM" ] && DM_LIST="$DM_LIST $F_DM"
    [ -n "$F_PM" ] && PM_LIST="$PM_LIST $F_PM"
done

N_DM=$(echo $DM_LIST | wc -w)
echo "Journée EDT ${DATE_J} : ${N_DM} fichiers dm"
echo "Ranks MPI : ${SLURM_NTASKS:-$(nproc)}"
mkdir -p ${OUT_DIR} logs

export SLURM_PMIXP_TIMEOUT=300

# ─── Lancement ───────────────────────────────────────────────────────────────
srun --export=ALL ${PYTHON_BIN} ${SCRIPT_DIR}/calc_indices_ucd_mpi.py \
    --dm_list ${DM_LIST} \
    --pm_list ${PM_LIST} \
    --out     ${OUT_DIR}/INDICES_ucd_EDT${DATE_J}.nc \
    --member  ucd
