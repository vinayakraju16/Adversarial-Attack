# Train BERT, RoBERTa and Qwen3-0.6B (LoRA) one after another on the local GPU.
#   powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1
# Logs: logs\train_<name>.log, overall progress: logs\train_all.log
# A model whose models\tlink_<name>_final\training_stats.json already exists is skipped.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$Status = "logs\train_all.log"

$Jobs = @(
    @{ Name = "bert";       Args = @("--arch", "bert") },
    @{ Name = "roberta";    Args = @("--arch", "roberta") },
    @{ Name = "qwen3-0.6b"; Args = @("--arch", "qwen3-0.6b", "--epochs", "1", "--max-train-samples", "24000", "--batch-size", "16", "--lr", "2e-4", "--grad-checkpointing") }
)

foreach ($j in $Jobs) {
    $stats = "models\tlink_$($j.Name)_final\training_stats.json"
    if (Test-Path $stats) {
        Add-Content $Status "$(Get-Date -Format s) SKIP $($j.Name) (already trained)"
        continue
    }
    Add-Content $Status "$(Get-Date -Format s) START $($j.Name)"
    $log = "logs\train_$($j.Name).log"
    # cmd redirection keeps the log UTF-8 (PowerShell 5.1's *> writes UTF-16)
    $env:PYTHONUNBUFFERED = "1"
    cmd /c "`"$Py`" train.py $($j.Args -join ' ') > $log 2>&1"
    Add-Content $Status "$(Get-Date -Format s) END $($j.Name) exit=$LASTEXITCODE"
}
Add-Content $Status "$(Get-Date -Format s) ALL DONE"
