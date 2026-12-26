# Bedrock report job (LLM labels + embeddings).
# Usage: .\jobs\submit_reports.ps1 [-Limit 20]
#   re-extract labels with another LLM, embeddings skipped, new output folder (earlier results stay untouched):
#   .\jobs\submit_reports.ps1 -Llm global.anthropic.claude-sonnet-5-5 -Tag sonnet55 -SkipEmb
param([int]$Limit = 0, [string]$Llm = '', [string]$Tag = '', [switch]$SkipEmb, [switch]$DryRun)
$ErrorActionPreference = 'Stop'
$root = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03'
$name = "p3t03-liver-reports$(if ($Tag) { '-' + $Tag })$(if ($Limit) { '-smoke' })-$(Get-Date -Format 'MMdd-HHmm')"
$ch = @{
    split = @{ uri = "$root/02_results/split/"; mode = 'File' }
    meta = @{ uri = "$root/01_data/cancerverse/metadata/"; mode = 'File' }
}
$envs = @{ LIMIT = "$Limit"; THREADS = '8' }
if ($Llm) { $envs.LLM_IDS = $Llm }
if ($SkipEmb) { $envs.SKIP_EMB = '1' }
& (Join-Path $PSScriptRoot 'common\submit_job.ps1') -JobName $name -SourceDir (Join-Path $PSScriptRoot 'reports') `
    -EntryPoint 'reports_entry.py' -InstanceType 'ml.m5.xlarge' -Cpu -VolumeGB 30 -MaxHours 4 -Channels $ch `
    -Env $envs -CheckpointS3 "$root/02_results/reports/$name/" -DryRun:$DryRun
