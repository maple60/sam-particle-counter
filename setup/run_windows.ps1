# Prepare and launch SAM Particle Counter (Windows). Started by run_windows.bat.
#
# 1. Installs uv if it is missing (after asking).
# 2. If this folder is a git clone, offers to update it when a newer version
#    is on GitHub.
# 3. Starts the app with uv. The first run downloads Python, PyTorch (CUDA
#    build), SAM2 and the SAM2 checkpoint, several GB in total; later runs
#    start right away. Versions are pinned by uv.lock.
#
# NOTE: keep this file ASCII only (Windows PowerShell reads it in the system
# code page).

$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Confirm-Choice([string]$Question) {
    $answer = Read-Host "$Question [y/N]"
    return $answer -match '^(y|yes)$'
}

# ---- uv ---------------------------------------------------------------
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $uvDir = Join-Path $env:USERPROFILE '.local\bin'
    if (-not (Test-Path (Join-Path $uvDir 'uv.exe'))) {
        Write-Host 'uv is not installed. This app uses it to install and run itself.'
        if (-not (Confirm-Choice 'Install uv now (from https://astral.sh/uv)?')) {
            Write-Host 'Install uv from https://docs.astral.sh/uv/getting-started/installation/'
            Write-Host 'and run this script again.'
            exit 1
        }
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    }
    $env:Path = "$uvDir;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host '[Error] uv could not be found after installing it.'
        exit 1
    }
}

# ---- Updates (git clones only) ----------------------------------------
if ((Test-Path .git) -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $env:GIT_TERMINAL_PROMPT = '0'
    git fetch --quiet 2>$null
    if ($LASTEXITCODE -eq 0) {
        $behind = git rev-list --count 'HEAD..@{u}' 2>$null
        if ($LASTEXITCODE -eq 0 -and [int]$behind -gt 0) {
            Write-Host "A newer version is available ($behind new commits on GitHub)."
            if (Confirm-Choice 'Update now?') {
                git pull --ff-only
                if ($LASTEXITCODE -ne 0) {
                    Write-Host '[Warning] The update failed. Starting the current version.'
                }
            }
        }
    }
    else {
        Write-Host '[Info] Could not check for updates (offline?).'
    }
}

# ---- Launch -----------------------------------------------------------
Write-Host 'Preparing and launching SAM Particle Counter...'
uv run --frozen --no-dev sam-particle-counter @args
if ($LASTEXITCODE -ne 0) {
    Write-Host ''
    Write-Host '[Error] SAM Particle Counter exited with an error. See the messages above.'
}
exit $LASTEXITCODE
