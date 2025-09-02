#!/usr/bin/env bash
set -euo pipefail

# How many seconds to wait between retries
RETRY_SLEEP=5

# Helper function: keep retrying the download until it exits successfully
download_retry() {
  local args=("$@")
  local name="${args[0]}"
  echo "Starting download: ${args[*]}"
  until hf download "${args[@]}"; do
    echo "  › Download of '${name}' failed. Retrying in ${RETRY_SLEEP}s…"
    sleep "${RETRY_SLEEP}"
  done
  echo "  ✔ Download of '${name}' completed."
}

# Ensure huggingface-cli is in your PATH
command -v huggingface-cli >/dev/null || {
  echo "Error: huggingface-cli not found in PATH" >&2
  exit 1
}

# Start all downloads
# download_retry Wan-AI/Wan2.1-T2V-14B --local-dir ./pretrained_models/Wan2.1-T2V-14B
# download_retry OmniAvatar/OmniAvatar-14B --local-dir ./pretrained_models/OmniAvatar-14B
download_retry MuteApo/RealCam-I2V --local-dir ./pretrained/RealCam-I2V
download_retry zai-org/CogVideoX1.5-5B-I2V --local-dir ./pretrained/CogVideoX1.5-5B-I2V
download_retry JUGGHM/Metric3D --local-dir ./pretrained/Metric3D
download_retry Qwen/Qwen2.5-VL-7B-Instruct --local-dir ./pretrained/Qwen2.5-VL-7B-Instruct
# download_retry facebook/wav2vec2-base-960h --local-dir ./pretrained_models/wav2vec2-base-960h


echo "All downloads finished successfully."
