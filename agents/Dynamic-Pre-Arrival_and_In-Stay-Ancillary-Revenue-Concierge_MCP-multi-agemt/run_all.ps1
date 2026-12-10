# data -> cards -> training -> Flask -> Streamlit -> Playwright screenshots (native PowerShell)
#   .\run_all.ps1           run the pipeline, then keep both servers up (Enter to stop)
#   .\run_all.ps1 --exit    run the pipeline and stop the servers
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if ($env:PYTHON) { $env:PYTHON } else { (Get-Command python).Source }
$env:PYTHONUTF8 = "1"
$apiPort = if ($env:ARC_API_PORT) { $env:ARC_API_PORT } else { "5000" }
$uiPort = if ($env:ARC_UI_PORT) { $env:ARC_UI_PORT } else { "8501" }

function Invoke-Step([string[]]$Arguments) {
    & $py @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed: $($Arguments -join ' ')" }
}
function Wait-Url([string]$Url) {
    foreach ($i in 1..180) {
        try { Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 3 | Out-Null; return } catch { Start-Sleep 1 }
    }
    throw "not reachable: $Url"
}

Invoke-Step "data/synthetic_generator.py"
Invoke-Step "assets/generate_property_cards.py"
Invoke-Step "ml/train_propensity_pricing.py"

$servers = @()
try {
    New-Item -ItemType Directory -Force outputs/logs | Out-Null
    $servers += Start-Process $py -ArgumentList "api/app.py" -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput outputs/logs/flask.out -RedirectStandardError outputs/logs/flask.err.out
    $servers += Start-Process $py -PassThru -WindowStyle Hidden -ArgumentList `
        "-m streamlit run ui/streamlit_app.py --server.headless=true --server.port=$uiPort --server.address=127.0.0.1 --browser.gatherUsageStats=false" `
        -RedirectStandardOutput outputs/logs/streamlit.out -RedirectStandardError outputs/logs/streamlit.err.out
    Wait-Url "http://127.0.0.1:$apiPort/api/v1/health"
    Wait-Url "http://127.0.0.1:$uiPort/_stcore/health"
    Invoke-Step "tests/verify_e2e_playwright.py"
    if ($args -notcontains "--exit") {
        Read-Host "API http://127.0.0.1:$apiPort/apidocs  UI http://127.0.0.1:$uiPort  (Enter to stop)"
    }
}
finally {
    # /T also stops child processes started by a venv's python launcher
    foreach ($s in $servers) { if (-not $s.HasExited) { taskkill /PID $s.Id /T /F | Out-Null } }
}
