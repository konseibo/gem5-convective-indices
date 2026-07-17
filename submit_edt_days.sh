#!/bin/bash
# submit_edt_days.sh
# Soumet un job INDICES par journée EDT (05h UTC jour J → 04h UTC jour J+1)
#
# Usage : bash submit_edt_days.sh 20230604 [20230605 ...]

SCRIPT_DIR=/home/konseibo/projects/rrg-gachon/konseibo/CAPE/method3
BASE=/home/konseibo/projects/rrg-gachon/roberge/Output/GEM511/ARRIME/Cascades_CORDEX/CLASSIC/ucd/Samples
OUT_DIR=/home/konseibo/scratch/CAPE/ucd
PYTHON_BIN=/home/konseibo/ENV/konsEnv/bin/python
NTASKS=${NTASKS:-1024}

for DATE_J in "$@"; do
    DATE_J1=$(date -d "${DATE_J} + 1 day" +%Y%m%d)
    MONTH_J=$(echo  $DATE_J  | cut -c1-6)
    MONTH_J1=$(echo $DATE_J1 | cut -c1-6)
    DAY_J1=$(echo   $DATE_J1 | cut -c7-8)
    DIR_J=${BASE}/ucd_${MONTH_J}
    DIR_J1=${BASE}/ucd_${MONTH_J1}

    DM_LIST=""
    PM_LIST=""
    N_DM=0

    for HH in 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20 21 22 23; do
        F_DM=$(ls ${DIR_J}/dm*${DATE_J}.${HH}h 2>/dev/null | head -1)
        F_PM=$(ls ${DIR_J}/pm*${DATE_J}.${HH}h 2>/dev/null | head -1)
        if [ -n "$F_DM" ]; then DM_LIST="$DM_LIST $F_DM"; N_DM=$((N_DM+1)); fi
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
        if [ -n "$F_DM" ]; then DM_LIST="$DM_LIST $F_DM"; N_DM=$((N_DM+1)); fi
        [ -n "$F_PM" ] && PM_LIST="$PM_LIST $F_PM"
    done

    echo "Journée EDT ${DATE_J} (${DATE_J}.05h → ${DATE_J1}.04h)"
    echo "  dm : ${N_DM} fichiers"
    [ "$N_DM" -lt 24 ] && echo "  ATTENTION : seulement ${N_DM}/24 fichiers dm"

    OUT_NC=${OUT_DIR}/INDICES_ucd_EDT${DATE_J}.nc
    LOG_OUT=${SCRIPT_DIR}/logs/idx_ucd_${DATE_J}_%j.out
    LOG_ERR=${SCRIPT_DIR}/logs/idx_ucd_${DATE_J}_%j.err

    # Générer un script SBATCH temporaire pour cette journée
    # (évite les problèmes d'expansion de variables dans --wrap)
    TMP_SCRIPT=$(mktemp /tmp/sbatch_${DATE_J}_XXXXXX.sh)
    cat > ${TMP_SCRIPT} << SBATCH_EOF
#!/bin/bash
#SBATCH --job-name=idx_${DATE_J}
#SBATCH --account=rrg-gachon
#SBATCH --ntasks=${NTASKS}
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M
#SBATCH --time=02:30:00
#SBATCH --output=${LOG_OUT}
#SBATCH --error=${LOG_ERR}

module purge
module load StdEnv/2023 gcc/12.3 arrow/23.0.1 rpncomm python/3.13.2 \
    scipy-stack/2026a ipykernel/2026a openmpi/4.1.5 mpi4py \
    geos proj netcdf qt/5.15.11
source /home/konseibo/ENV/konsEnv/bin/activate
mkdir -p ${OUT_DIR} ${SCRIPT_DIR}/logs
export SLURM_PMIXP_TIMEOUT=300

srun ${PYTHON_BIN} ${SCRIPT_DIR}/calc_indices_ucd_mpi.py \
    --dm_list ${DM_LIST} \
    --pm_list ${PM_LIST} \
    --out     ${OUT_NC} \
    --member  ucd
SBATCH_EOF

    JOB=$(sbatch --parsable ${TMP_SCRIPT})
    rm -f ${TMP_SCRIPT}
    echo "  → job ${JOB}"
    echo
done
