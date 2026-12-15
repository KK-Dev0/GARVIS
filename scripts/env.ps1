# Source this script in PowerShell: `. .\scripts\env.ps1`
# Forces all Python, uv, pip, Hugging Face, and Playwright caches onto D: (project-local .cache)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CacheRoot = Join-Path $ProjectRoot ".cache"
$ToolsRoot = Join-Path $ProjectRoot ".tools"

$env:TRIAGE_PROJECT_ROOT = $ProjectRoot
$env:TRIAGE_CACHE_DIR = $CacheRoot
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $CacheRoot "uv-python"
$env:UV_PYTHON_BIN_DIR = Join-Path $CacheRoot "uv-bin"
$env:UV_TOOL_DIR = Join-Path $CacheRoot "uv-tools"
$env:UV_TOOL_BIN_DIR = Join-Path $CacheRoot "uv-tool-bin"
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $CacheRoot "playwright"

$uvBin = Join-Path $ToolsRoot "uv_pkg\bin"
$uvFallbackBin = Join-Path $ToolsRoot "uv_pkg\Scripts"
$venvScripts = Join-Path $ProjectRoot ".venv\Scripts"

foreach ($dir in @($venvScripts, $uvBin, $uvFallbackBin)) {
    if ((Test-Path $dir) -and ($env:PATH -notlike "*$dir*")) {
        $env:PATH = "$dir;$env:PATH"
    }
}
