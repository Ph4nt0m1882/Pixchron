#!/usr/bin/env bash
# Auto-restarting supervisor for long Pixchron Stage 0 runs.
# Automatically resumes from <output_dir>/checkpoints/latest.pt on unexpected non-zero exit.

set -u

OUTPUT_DIR="${1:-outputs/stage0_v3_15h}"
shift || true

mkdir -p "${OUTPUT_DIR}"
LOG_FILE="${OUTPUT_DIR}/train.log"
LATEST_CKPT="${OUTPUT_DIR}/checkpoints/latest.pt"
MAX_RETRIES=10
attempt=0

while true; do
    RESUME_ARGS=()
    if [[ -f "${LATEST_CKPT}" ]]; then
        RESUME_ARGS=(--resume "${LATEST_CKPT}")
        echo "[watchdog $(date -Iseconds)] Resuming from ${LATEST_CKPT} (attempt ${attempt})" | tee -a "${LOG_FILE}"
    else
        echo "[watchdog $(date -Iseconds)] Starting fresh run in ${OUTPUT_DIR}" | tee -a "${LOG_FILE}"
    fi

    .venv/bin/pixchron-stage0 --output-dir "${OUTPUT_DIR}" "${RESUME_ARGS[@]}" "$@" 2>&1 | tee -a "${LOG_FILE}"
    rc="${PIPESTATUS[0]}"

    if [[ "${rc}" -eq 0 ]]; then
        echo "[watchdog $(date -Iseconds)] Training completed cleanly (exit 0)." | tee -a "${LOG_FILE}"
        exit 0
    fi

    attempt=$((attempt + 1))
    if [[ "${attempt}" -ge "${MAX_RETRIES}" ]]; then
        echo "[watchdog $(date -Iseconds)] Reached max retries (${MAX_RETRIES}), last rc=${rc}. Aborting." | tee -a "${LOG_FILE}"
        exit "${rc}"
    fi
    echo "[watchdog $(date -Iseconds)] Process exited with rc=${rc}; restarting in 5s..." | tee -a "${LOG_FILE}"
    sleep 5
done
