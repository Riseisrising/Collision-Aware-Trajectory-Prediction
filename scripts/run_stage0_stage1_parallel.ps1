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

# Stage 0: self-trained baseline on ETH and UNIV.
foreach ($scene in @("eth", "univ")) {
    $tag = "stage0-baseline-$scene-rep0"
    Add-TrainJob -Tag $tag -ArgList @(
        $TrainScript,
        "--dataset", $scene,
        "--tag", $tag,
        "--collision_loss", "none",
        "--lambda_col", "0",
        "--num_epochs", "250",
        "--lr", "0.01",
        "--use_lrschd",
        "--lr_sh_rate", "150"
    )
}

# Stage 1: loss-family screening on ETH and UNIV.
$losses = @("hinge", "exp", "inv", "gauss", "ecp", "analytic", "ttc", "social_mask")
$lambdas = @("0.1", "1.0")

foreach ($scene in @("eth", "univ")) {
    foreach ($lossName in $losses) {
        foreach ($lambda in $lambdas) {
            $lambdaTag = $lambda.Replace(".", "p")
            $tag = "stage1-$scene-$lossName-lam$lambdaTag-rep0"
            $argList = @(
                $TrainScript,
                "--dataset", $scene,
                "--tag", $tag,
                "--collision_loss", $lossName,
                "--lambda_col", $lambda,
                "--d_min", "0.2",
                "--num_epochs", "250",
                "--lr", "0.01",
                "--use_lrschd",
                "--lr_sh_rate", "150"
            )

            if ($lossName -eq "ecp") {
                $argList += @("--ecp_k", "10")
            }
            elseif ($lossName -eq "analytic") {
                $argList += @("--analytic_beta", "10")
            }
            elseif ($lossName -eq "ttc") {
                $argList += @("--ttc_threshold", "2.0", "--ttc_beta", "5.0")
            }
            elseif ($lossName -eq "social_mask") {
                $argList += @("--d_group", "0.5", "--mask_weight", "0.1", "--base_loss", "hinge")
            }

            Add-TrainJob -Tag $tag -ArgList $argList
        }
    }
}

Write-Host "[runner] queued $($jobs.Count) training jobs"
Write-Host "[runner] MaxParallel=$MaxParallel ThreadsPerRun=$ThreadsPerRun"

$running = @()
foreach ($job in $jobs) {
    $donePath = Join-Path $Root "experiments\checkpoint\$($job.Tag)\val_best.pth"
    if (Test-Path $donePath) {
        Write-Host "[skip] $($job.Tag) already has val_best.pth"
        continue
    }

    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) {
        Start-Sleep -Seconds 30
        $running = @($running | Where-Object { -not $_.HasExited })
    }

    Write-Host "[start] $($job.Tag)"
    $outLog = Join-Path $Root "experiments\logs\$($job.Tag).out.log"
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

Write-Host "[runner] training jobs finished"

Write-Host "[eval] Stage 0 baseline"
& python $EvalScript --pattern ".\experiments\checkpoint\stage0-baseline-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "experiments\results\stage0_baseline_k20.csv"

Write-Host "[eval] Stage 1 loss screen"
& python $EvalScript --pattern ".\experiments\checkpoint\stage1-*" --ksteps 20 --d_col 0.2 --dt 0.4 --output "experiments\results\stage1_loss_screen_k20.csv"

Write-Host "[runner] Stage 0/1 complete"
