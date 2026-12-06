#!/usr/bin/env bash
# Prepare and launch SAM Particle Counter (macOS / Linux).
# macOS: double-click setup/run_macos.command. Linux: run ./setup/run.sh
#
# 1. Installs uv if it is missing (after asking).
# 2. If this folder is a git clone, offers to update it when a newer version
#    is on GitHub.
# 3. Starts the app with uv. The first run downloads Python, PyTorch, SAM2
#    and the SAM2 checkpoint (several GB on Linux); later runs start right
#    away. Versions are pinned by uv.lock.
#
# Everything runs inside main(): bash reads a script while running it, and
# the update step can rewrite this file. A function is read in full first.

main() {
  cd "$(dirname "$0")/.." || return 1

  confirm() {
    local answer
    read -r -p "$1 [y/N] " answer
    [[ "$answer" =~ ^[Yy]([Ee][Ss])?$ ]]
  }

  # ---- uv -------------------------------------------------------------
  if ! command -v uv >/dev/null 2>&1; then
    if [ ! -x "$HOME/.local/bin/uv" ]; then
      echo "uv is not installed. This app uses it to install and run itself."
      if ! confirm "Install uv now (from https://astral.sh/uv)?"; then
        echo "Install uv from https://docs.astral.sh/uv/getting-started/installation/"
        echo "and run this script again."
        return 1
      fi
      curl -LsSf https://astral.sh/uv/install.sh | sh || return 1
    fi
    export PATH="$HOME/.local/bin:$PATH"
  fi

  # ---- Updates (git clones only) ---------------------------------------
  if [ -d .git ] && command -v git >/dev/null 2>&1; then
    if GIT_TERMINAL_PROMPT=0 git fetch --quiet 2>/dev/null; then
      local behind
      behind=$(git rev-list --count 'HEAD..@{u}' 2>/dev/null) || behind=0
      if [ "${behind:-0}" -gt 0 ]; then
        echo "A newer version is available ($behind new commits on GitHub)."
        if confirm "Update now?"; then
          git pull --ff-only || echo "[Warning] The update failed. Starting the current version."
        fi
      fi
    else
      echo "[Info] Could not check for updates (offline?)."
    fi
  fi

  # ---- Launch -----------------------------------------------------------
  echo "Preparing and launching SAM Particle Counter..."
  uv run --frozen --no-dev sam-particle-counter "$@"
}

main "$@"
exit $?
