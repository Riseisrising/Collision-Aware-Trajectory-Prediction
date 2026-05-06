param(
    [int]$MaxParallel = 3,
    [int]$ThreadsPerRun = 4
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $ScriptDir
Set-Location $Root
$TrainScript = Join-Path $Root "scripts\train.py"
$EvalScript = Join-Path $Root "scripts\eval_all.py"

New-Item -ItemType Directory -Force (Join-Path $Root "experiments\logs"), (Join-Path $Root "experiments\results") | Out-Null

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OMP_NUM_THREADS = "$ThreadsPerRun"
$env:MKL_NUM_THREADS = "$ThreadsPerRun"
$env:OPENBLAS_NUM_THREADS = "$ThreadsPerRun"
$env:NUMEXPR_NUM_THREADS = "$ThreadsPerRun"

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runnerLog = Join-Path $Root "experiments\logs\runner_stage2_dmin_$stamp.log"

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -Path $runnerLog -Value $line
    Write-Host $line
}

$jobs = @()

function Add-TrainJob {
    param(
        [string]$Tag,
        [string[]]$ArgList
    )

    $script:jobs += [pscustomobject]@{
        Tag = $Tag
        Arguments = $ArgList
    }
}

$scenes = @("eth", "univ")
$configs = @(
    [pscustomobject]@{ Loss = "gauss"; Lambda = "0.03" },
    [pscustomobject]@{ Loss = "inv"; Lambda = "1.0" },
    [pscustomobject]@{ Loss = "analytic"; Lambda = "0.1" }
)

# d_min=0.2 was already trained in the Stage 2 lambda scan.
$dmins = @("0.15", "0.3", "0.5")

foreach ($scene in $scenes) {
    foreach ($config in $configs) {
        foreach ($dmin in $dmins) {
            $lambdaTag = $config.Lambda.Replace(".", "p")
            $dminTag = $dmin.Replace(".", "p")
            $tag = "stage2-dmin-$scene-$($config.Loss)-lam$lambdaTag-d$dminTag-rep0"
            $argList = @(
                $TrainScript,
                "--dataset", $scene,
                "--tag", $tag,
                "--collision_loss", $config.Loss,
                "--lambda_col", $config.Lambda,
                "--d_min", $dmin,
                "--num_epochs", "250",
                "--lr", "0.01",
                "--use_lrschd",
                "--lr_sh_rate", "150"
            )

            if ($config.Loss -eq "analytic") {
                $argList += @("--analytic_beta", "10")
            }

            Add-TrainJob -Tag $tag -ArgList $argList
        }
    }
}

Write-Log "queued $($jobs.Count) Stage 2 d_min-scan jobs"
Write-Log "MaxParallel=$MaxParallel ThreadsPerRun=$ThreadsPerRun"

$running = @()
foreach ($job in $jobs) {
    $outLog = Join-Path $Root "experiments\logs\$($job.Tag).out.log"
    $completed = (Test-Path $outLog) -and (Select-String -Path $outLog -Pattern "Epoch: .* : 249" -Quiet)
    if ($completed) {
        Write-Log "skip $($job.Tag): completed epoch 249"
        continue
    }

    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) {
        Start-Sleep -Seconds 30
        $running = @($running | Where-Object { -not $_.HasExited })
    }

    Write-Log "start $($job.Tag)"
    $errLog = Join-Path $Root "experiments\logs\$($job.Tag).err.log"
    $process = Start-Process `
        -FilePath "python" `
        -ArgumentList $job.Arguments `
        -WorkingDirectory $Root `
        -RedirectStandardOutput $outLog `
        -RedirectStandardError $errLog `
        -WindowStyle Hidden `
        -PassThru
    $running += $process
}

if ($running.Count -gt 0) {
    $running | Wait-Process
}

Write-Log "training jobs finished"

$evalLog = Join-Path $Root "experiments\logs\stage2_dmin_eval_$stamp.log"
Write-Log "eval Stage 2 d_min scan"
& python $EvalScript --pattern ".\experiments\checkpoint\stage2-dmin-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "experiments\results\stage2_dmin_scan_k20.csv" 2>&1 | Tee-Object -FilePath $evalLog

Write-Log "Stage 2 d_min scan complete"
