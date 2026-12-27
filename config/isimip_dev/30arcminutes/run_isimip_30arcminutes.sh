#!/usr/bin/env bash
#SBATCH --job-name=isimip_30min
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=5-00:00:00
#SBATCH --output=isimip_30min_%j.out
set -euo pipefail

# Global 30 arcmin ISIMIP3a run (histsoc) for the full period of the forcing.
#
#   sbatch run_isimip_30arcminutes.sh
#
# It is one process of about 9 seconds per day, so almost an hour per (spin-up) year.
# The model itself is called in dev_isimip_30arcminutes.sh.

# a full path, because slurm runs a copy of this script from another folder
CONFIG_DIR=/scratch/depfg/7006713/isimip/model/PCR-GLOBWB_model/config/isimip_dev/30arcminutes

export START_DATE="${START_DATE:-1979-01-01}"
export END_DATE="${END_DATE:-2019-12-31}"

# the first year is repeated this many times; check the groundwater storage before using the results
export SPINUP_YEARS="${SPINUP_YEARS:-10}"

# earlier output in this folder is overwritten
export OUTPUT_DIR="${OUTPUT_DIR:-/scratch/depfg/7006713/isimip/data/output/isimip/30arcminutes_histsoc}"

"$CONFIG_DIR/dev_isimip_30arcminutes.sh"
