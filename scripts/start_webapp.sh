#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/.." && pwd)"
node_version="$(tr -d '[:space:]' < "${repo_dir}/.nvmrc")"
nvm_install_version="v0.40.4"

export NVM_DIR="${NVM_DIR:-${HOME}/.nvm}"

if [[ ! -s "${NVM_DIR}/nvm.sh" ]]; then
  echo "Installing nvm ${nvm_install_version}..."
  curl -fsSL "https://raw.githubusercontent.com/nvm-sh/nvm/${nvm_install_version}/install.sh" \
    | NVM_DIR="${NVM_DIR}" PROFILE=/dev/null METHOD=script bash
fi

# nvm is a shell function and must be loaded into this process.
source "${NVM_DIR}/nvm.sh"

echo "Installing and selecting Node.js ${node_version}..."
nvm install "${node_version}"
nvm use "${node_version}"

echo "Installing web application dependencies..."
npm --prefix "${repo_dir}/webapp" install

if [[ "${1:-}" == "--setup-only" ]]; then
  echo "Web application setup complete."
  exit 0
fi

echo "Starting the Angular application..."
exec npm --prefix "${repo_dir}/webapp" start -- --open
