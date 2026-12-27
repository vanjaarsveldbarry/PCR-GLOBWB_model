#!/usr/bin/env bash
set -euo pipefail

# PCR-GLOBWB coupled to MODFLOW: every clone runs in its own process, and at the end of each month
# their fluxes are merged for one MODFLOW model that covers all clones.

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CONFIG_DIR/../../.." && pwd)"

# do not run from within OUTPUT_DIR, as it is deleted below
cd "$REPO_ROOT"

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
DATA_DIR="$(cd "$REPO_ROOT/../../data" && pwd)"

# use full months, as MODFLOW runs at the end of each month (its results are used from the next month)
# November and December: monthly, annual and state merging only happen on 31 December,
# and the monthly merging needs at least two months (with one month, the merged monthly files are empty)
START_DATE=2000-11-01
END_DATE=2000-12-31

# number of times that START_DATE until 31 December of the same year is repeated before the actual run
# (PCR-GLOBWB and MODFLOW together; set START_DATE to 1 January to repeat full years)
SPINUP_YEARS=0

INPUT_DIR="$DATA_DIR/input/aqueduct/input"
OUTPUT_DIR="$DATA_DIR/output/aqueduct_dev/5arcminutes_modflow_M33_M34_test"

# M33 and M34: Scandinavia and the Baltic, the smallest two clones with a long shared border
# (number_of_clones and the extent in the ini file must match this selection)
CLONES=(33 34)
MASK_DIR="$INPUT_DIR/general/cloneMaps/global_parallelization"

# the aqueduct inputs have no meteorological forcing, so take it from the catalogue (1979-2019)
FORCING_DIR=/scratch/depfg/7006713/isimip_data_catalogue/isimip_parameterization/data_catalogue/CATALOGUE/GLOBAL_INPUTS/forcing/gswp3-w5e5

# states at the end of the day before START_DATE (see aqueduct/states/notes.txt for available dates)
STATE_DIR="$DATA_DIR/input/aqueduct/states/gswp3-w5e5/historical-reference/begin_from_1960/global/states"
STATE_DATE=1999-12-31

INI_FILE="$CONFIG_DIR/pcrglobwb_modflow_aqueduct_5arcminutes.ini"

# ---------------------------------------------------------------------------
# preparation (earlier output in OUTPUT_DIR must go, as its "are_ready" files would break the synchronisation)
# ---------------------------------------------------------------------------
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/console"

eval "$(pixi shell-hook --manifest-path "$REPO_ROOT/pixi.toml")"

python "$CONFIG_DIR/make_dev_clonemaps.py" "$MASK_DIR" "$OUTPUT_DIR/clonemaps" "${CLONES[@]}"

# ---------------------------------------------------------------------------
# PCR-GLOBWB (one process per clone) and MODFLOW (one process)
# ---------------------------------------------------------------------------
# the processes wait for each other, so stop all of them if one fails
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

COMMON_ARGS=(
    -mod "$OUTPUT_DIR"
    -mid "$INPUT_DIR"
    -sd "$START_DATE"
    -ed "$END_DATE"
    -num_of_sp_years "$SPINUP_YEARS"
    -misd "$STATE_DIR"
    -dfis "$STATE_DATE"
)

for i in $(seq 1 ${#CLONES[@]}); do
    python "$REPO_ROOT/model/deterministic_runner_with_arguments.py" "$INI_FILE" parallel "$i" \
        "${COMMON_ARGS[@]}" \
        -clonemap "$OUTPUT_DIR/clonemaps/mask_M%d" \
        -pff "$FORCING_DIR/pr_1979-2019.nc" \
        -tff "$FORCING_DIR/tas_1979-2019.nc" \
        -presff "$FORCING_DIR/ps_1979-2019.nc" \
        -windff "$FORCING_DIR/sfcwind_1979-2019.nc" \
        -swradff "$FORCING_DIR/rsds_1979-2019.nc" \
        -relhumff "$FORCING_DIR/hurs_1979-2019.nc" \
        > "$OUTPUT_DIR/console/clone_$i.txt" 2>&1 &
done

python "$REPO_ROOT/model/deterministic_runner_merging_with_arguments.py" "$INI_FILE" parallel \
    "${COMMON_ARGS[@]}" \
    > "$OUTPUT_DIR/console/modflow.txt" 2>&1 &

for _ in $(jobs -p); do
    wait -n || { echo "a process failed, see $OUTPUT_DIR/console" >&2; exit 1; }
done

echo "finished: $OUTPUT_DIR"
