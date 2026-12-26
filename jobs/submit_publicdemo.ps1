# T4L on public CT that may be redistributed (TCIA HCC-TACE-Seg, CC BY 4.0). See jobs/publicdemo/publicdemo_entry.py.
# Usage: .\jobs\submit_publicdemo.ps1 [-Instance ml.g5.xlarge] [-Patients HCC_001,HCC_002] [-DryRun]
param(
    [string]$Instance = 'ml.g5.xlarge',
    [string[]]$Patients = (1..10 | ForEach-Object { 'HCC_{0:d3}' -f $_ }),
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$model = "$root/02_results/seg/p3t03-liver-seglong-t4l-1222-1020/nnUNet_results_T4L/Dataset602_CVLiverPancLesion/nnUNetTrainer_500ep_lr1e3__nnUNetPlannerResEncM_torchres_isotropic__3d_fullres/"
$name = "p3t03-liver-publicdemo-$(Get-Date -Format 'MMdd-HHmm')"
$stage = Join-Path $env:TEMP "src_$name"
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'publicdemo\publicdemo_entry.py') $stage
Copy-Item (Join-Path $PSScriptRoot 'seg\infer_worker.py') $stage
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir $stage -EntryPoint 'publicdemo_entry.py' `
    -InstanceType $Instance -VolumeGB 100 -MaxHours 3 -Channels @{ model = @{ uri = $model; mode = 'File' } } `
    -Env @{ PATIENTS = ($Patients -join ',') } -CheckpointS3 "$root/02_results/liver/publicdemo/$name/" -DryRun:$DryRun
