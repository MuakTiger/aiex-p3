# Batch 1 jobs (stage 0 overlap check, stage 2 segmentation, organ/T1 inference).
# Usage: .\jobs\submit_batch1.ps1 -Which overlap|train_eval|infer [-Smoke] [-Instance ml.g6e.12xlarge] [-DryRun]
param(
    [Parameter(Mandatory)] [ValidateSet('overlap', 'train_eval', 'train_long', 'infer')] [string]$Which,
    [string]$Instance = '',
    [string]$LongRuns = 'T2L,T3L',
    [switch]$Smoke,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$stamp = Get-Date -Format 'MMdd-HHmm'
$submit = Join-Path $PSScriptRoot 'common\submit_job.ps1'
$ct = @{ uri = "$root/01_data/cancerverse/ct/"; mode = 'FastFile' }
$split = @{ uri = "$root/02_results/split/"; mode = 'File' }
$sfx = if ($Smoke) { '-smoke' } else { '' }

switch ($Which) {
    'overlap' {
        $name = "p3t03-liver-overlap$sfx-$stamp"
        & $submit -JobName $name -SourceDir (Join-Path $PSScriptRoot 'overlap') -EntryPoint 'overlap_entry.py' `
            -InstanceType $(if ($Instance) { $Instance } else { 'ml.m5.4xlarge' }) -Cpu -VolumeGB 200 -MaxHours 8 `
            -Channels @{ ct = $ct; split = $split } -Env @{ NUM_PROC = '14' } `
            -CheckpointS3 "$root/02_results/overlap/$name/" -DryRun:$DryRun
    }
    'train_eval' {
        $name = "p3t03-liver-seg$sfx-$stamp"
        & $submit -JobName $name -SourceDir (Join-Path $PSScriptRoot 'seg') -EntryPoint 'seg_entry.py' `
            -InstanceType $(if ($Instance) { $Instance } else { 'ml.g6e.12xlarge' }) -VolumeGB 1000 -MaxHours 20 `
            -Channels @{ ct = $ct; split = $split } -Env @{ MODE = 'train_eval'; EPOCHS = '100'; SMOKE = $(if ($Smoke) { '1' } else { '0' }) } `
            -CheckpointS3 "$root/02_results/seg/$name/" -DryRun:$DryRun
    }
    'train_long' {
        # -LongRuns T2L,T3L (default, done 12-21) or T4L (liver + pancreas, 500 ep)
        $name = "p3t03-liver-seglong$(if ($LongRuns -ne 'T2L,T3L') { '-' + ($LongRuns -replace ',', '').ToLower() })$sfx-$stamp"
        $chs = @{ ct = $ct; split = $split }
        if ($LongRuns -match 'T2L') {
            $chs.t2ckpt = @{ uri = "$root/02_results/seg/p3t03-liver-seg-1221-1338/nnUNet_results_T2/Dataset601_CVLiverLesion/nnUNetTrainer_100epochs__nnUNetPlannerResEncM_torchres_isotropic__3d_fullres/fold_0/checkpoint_final.pth"; mode = 'File' }
        }
        & $submit -JobName $name -SourceDir (Join-Path $PSScriptRoot 'seg') -EntryPoint 'seg_entry.py' `
            -InstanceType $(if ($Instance) { $Instance } else { 'ml.g6e.12xlarge' }) -VolumeGB 1000 -MaxHours 16 `
            -Channels $chs -Env @{ MODE = 'train_long'; LONG_RUNS = $LongRuns; SMOKE = $(if ($Smoke) { '1' } else { '0' }) } `
            -CheckpointS3 "$root/02_results/seg/$name/" -DryRun:$DryRun
    }
    'infer' {
        $name = "p3t03-liver-atlasinfer$sfx-$stamp"
        & $submit -JobName $name -SourceDir (Join-Path $PSScriptRoot 'seg') -EntryPoint 'seg_entry.py' `
            -InstanceType $(if ($Instance) { $Instance } else { 'ml.g5.12xlarge' }) -VolumeGB 300 -MaxHours 12 `
            -Channels @{ ct = $ct; split = $split } -Env @{ MODE = 'infer'; SMOKE = $(if ($Smoke) { '1' } else { '0' }) } `
            -CheckpointS3 "$root/02_results/seg/$name/" -DryRun:$DryRun
    }
}
