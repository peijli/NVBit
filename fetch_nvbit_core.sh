#!/usr/bin/env bash
# Download the NVBit core (libnvbit.a and headers) from NVIDIA's official
# release and install it into ./core next to this script.
#
# The core is NVIDIA proprietary software distributed under the EULA in
# EULA.txt, so it is not stored in this repository. Running this script
# means you accept that EULA.
#
# Usage: ./fetch_nvbit_core.sh [--force]
#   NVBIT_ARCH=x86_64|aarch64   override the detected host architecture
set -euo pipefail

NVBIT_VERSION="1.7.4"
RELEASE_TAG="v${NVBIT_VERSION}"
declare -A SHA256=(
  [x86_64]="57466abd15ba79067f6e81feec1d243ef6fcd2f12d3c0ad6b400fffe425ca51e"
  [aarch64]="ad89b4fe95443aa83af01d5caee74a10b2c02f93263d40a4dbd6410ce9235868"
)

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="${here}/core"
arch="${NVBIT_ARCH:-$(uname -m)}"
[[ "${arch}" == "arm64" ]] && arch="aarch64"

if [[ -z "${SHA256[${arch}]:-}" ]]; then
  echo "error: unsupported architecture '${arch}' (expected x86_64 or aarch64)" >&2
  exit 1
fi

if [[ -f "${dest}/libnvbit.a" && "${1:-}" != "--force" ]]; then
  echo "NVBit core already present at ${dest} (use --force to re-download)."
  exit 0
fi

tarball="nvbit-Linux-${arch}-${NVBIT_VERSION}.tar.bz2"
url="https://github.com/NVlabs/NVBit/releases/download/${RELEASE_TAG}/${tarball}"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

echo "Downloading ${url}"
if command -v curl >/dev/null 2>&1; then
  curl -fL --retry 3 -o "${tmp}/${tarball}" "${url}"
else
  wget -q -O "${tmp}/${tarball}" "${url}"
fi

echo "${SHA256[${arch}]}  ${tmp}/${tarball}" | sha256sum -c -

tar -xjf "${tmp}/${tarball}" -C "${tmp}" nvbit_release/core
rm -rf "${dest}"
mv "${tmp}/nvbit_release/core" "${dest}"
echo "Installed NVBit ${NVBIT_VERSION} core (${arch}) into ${dest}"
