#!/usr/bin/env bash
# Download the released SecureSpectra LibriSpeech checkpoints.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${SCRIPT_DIR}/SecureSpectra-main/libri_experiments"
RAW_BASE="https://raw.githubusercontent.com/UTAustin-SwarmLab/SecureSpectra/main/libri_experiments"
JSDELIVR_BASE="https://cdn.jsdelivr.net/gh/UTAustin-SwarmLab/SecureSpectra@main/libri_experiments"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

download() {
  local name="$1" expected="$2" size="$3"
  local target="${REPO_DIR}/${name}"
  if [[ -f "${target}" ]] && [[ "$(sha256 "${target}")" == "${expected}" ]] && [[ "$(stat -c %s "${target}" 2>/dev/null || stat -f %z "${target}")" == "${size}" ]]; then
    echo "已存在且校验通过: ${target}"
    return
  fi
  mkdir -p "${REPO_DIR}"
  local url
  for url in "${RAW_BASE}/${name}" "${JSDELIVR_BASE}/${name}"; do
    rm -f "${target}.part"
    echo "下载 ${url}"
    if curl -4 -fL --connect-timeout 15 --max-time 600 --retry 3 -o "${target}.part" "${url}"; then
      if [[ "$(sha256 "${target}.part")" == "${expected}" ]] && [[ "$(stat -c %s "${target}.part" 2>/dev/null || stat -f %z "${target}.part")" == "${size}" ]]; then
        mv "${target}.part" "${target}"
        echo "已保存并校验: ${target}"
        return
      fi
      echo "校验失败，尝试下一个地址: ${name}" >&2
    else
      echo "下载失败，尝试下一个地址: ${url}" >&2
    fi
  done
  rm -f "${target}.part"
  echo "所有下载地址均失败: ${name}" >&2
  exit 1
}


download "best_model_sign_libri.pt" "d41f844cb4da4e99d498e5b80e636c05494ae716188798e0f43499bd4eea2a6e" "1922346"
download "best_model_verify_libri.pt" "c8e1ec3f15ed53da38894e3c0e07689f960f9f2b5d7ca9df9d206823ca93dd47" "1598418"
