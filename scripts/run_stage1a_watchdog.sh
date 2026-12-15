#!/usr/bin/env bash
# Auto-restarting supervisor for Pixchron Stage 1A runs.

set -u

OUTPUT_DIR="${1:-outputs/stage1a}"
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
        echo "[watchdog $(date -Iseconds)] Resuming Stage 1A from ${LATEST_CKPT} (attempt ${attempt})" | tee -a "${LOG_FILE}"
    else
        echo "[watchdog $(date -Iseconds)] Starting fresh Stage 1A run in ${OUTPUT_DIR}" | tee -a "${LOG_FILE}"
    fi

    .venv/bin/pixchron-stage1a --output-dir "${OUTPUT_DIR}" "${RESUME_ARGS[@]}" "$@" 2>&1 | tee -a "${LOG_FILE}"
    rc="${PIPESTATUS[0]}"

    if [[ "${rc}" -eq 0 ]]; then
        echo "[watchdog $(date -Iseconds)] Stage 1A training completed cleanly (exit 0)." | tee -a "${LOG_FILE}"
        exit 0
    fi

    attempt=$((attempt + 1))
    if [[ "${attempt}" -ge "${MAX_RETRIES}" ]]; then
        echo "[watchdog $(date -Iseconds)] Reached max retries (${MAX_RETRIES}), last rc=${rc}. Aborting." | tee -a "${LOG_FILE}"
        exit "${rc}"
    fi
    echo "[watchdog $(date -Iseconds)] Exited with rc=${rc}; restarting in 5s..." | tee -a "${LOG_FILE}"
    sleep 5
done
