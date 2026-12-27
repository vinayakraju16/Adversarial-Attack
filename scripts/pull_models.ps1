$ErrorActionPreference = "Stop"

# Set these as environment variables (kept out of the repo), e.g. in PowerShell:
#   $env:ADV_REMOTE_HOST = "user@your-gpu-server"
#   $env:ADV_REMOTE_PATH = "~/adversarial-attack"
$RemoteHost     = if ($env:ADV_REMOTE_HOST) { $env:ADV_REMOTE_HOST } else { throw "Set `$env:ADV_REMOTE_HOST (e.g. user@gpu-server)" }
$RemoteRepoPath = if ($env:ADV_REMOTE_PATH) { $env:ADV_REMOTE_PATH } else { "~/adversarial-attack" }
$LocalRepoPath  = Split-Path -Parent $PSScriptRoot

$models = @("tlink_bert_final", "tlink_roberta_final")

foreach ($model in $models) {
    $localDest = Join-Path $LocalRepoPath "models\$model"
    New-Item -ItemType Directory -Force -Path $localDest | Out-Null
    Write-Host "[INFO] Pulling $model ..."
    scp -r "${RemoteHost}:${RemoteRepoPath}/models/${model}/." $localDest
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to pull $model"
        exit 1
    }
    Write-Host "[OK] $model saved to $localDest"
}

Write-Host ""
Write-Host "[DONE] Models saved to: $LocalRepoPath\models\"
Write-Host "[DONE] Run: python codes/predict.py"
