# Collect current results from S3 into one readable summary (no images, aggregate numbers only).
# Usage: .\tools\collect_results.ps1 [-SegJob ...] [-RepJob ...] [-PipeJob ...]
param(
    [string]$SegJob = 'p3t03-liver-seg-1221-1338',
    [string]$RepJob = 'p3t03-liver-repcontur-1221-1420',
    [string]$PipeJob = 'p3t03-liver-pipeline-1221-1558'
)
$aws = 'aws'
$R = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results'
$tmp = Join-Path $env:TEMP 'p3_collect'
New-Item -ItemType Directory -Force $tmp | Out-Null
$scans = Import-Csv (Join-Path $PSScriptRoot '..\build\split\scans.csv')
$cohort = @{}; $scans | ForEach-Object { $cohort[$_.cv_id] = $_.cohort }

function Get-Jsonl($uri) {
    $f = Join-Path $tmp ([IO.Path]::GetFileName($uri))
    & $aws s3 cp $uri $f --region ap-northeast-2 --only-show-errors 2>$null
    if (-not (Test-Path $f)) { return @() }
    Get-Content $f | Where-Object { $_.Trim() } | ForEach-Object { $_ -replace '\bNaN\b', 'null' | ConvertFrom-Json }
}
function Stat($vals) {
    $v = @($vals | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ } | Sort-Object)
    if (-not $v.Count) { return 'n=0' }
    $m = ($v | Measure-Object -Average).Average
    "n=$($v.Count) mean=$([math]::Round($m,3)) median=$([math]::Round($v[[int]($v.Count/2)],3))"
}
function Detect($rows, $organ) {
    # scan-level detection: lesion present in GT (>0.5 mL) vs predicted (>0.5 mL)
    $tp = 0; $fn = 0; $fp = 0; $tn = 0
    foreach ($r in $rows) {
        $g = $r."$($organ)_gt_ml"; $p = $r."$($organ)_pred_ml"
        if ($null -eq $g -or $null -eq $p) { continue }
        $gp = [double]$g -gt 0.5; $pp = [double]$p -gt 0.5
        if ($gp -and $pp) { $tp++ } elseif ($gp) { $fn++ } elseif ($pp) { $fp++ } else { $tn++ }
    }
    $sen = if ($tp + $fn) { [math]::Round($tp / ($tp + $fn), 3) } else { 'NA' }
    $spe = if ($tn + $fp) { [math]::Round($tn / ($tn + $fp), 3) } else { 'NA' }
    "scan-level sens=$sen spec=$spe (tp $tp fn $fn fp $fp tn $tn)"
}

"===== Stage 2 segmentation, test patients ($SegJob)"
foreach ($t in 'T1', 'T2', 'T3', 'T4') {
    $rows = @()
    foreach ($g in 0..3) { $rows += Get-Jsonl "$R/seg/$SegJob/pred/metrics_${t}_gpu$g.jsonl" }
    if (-not $rows.Count) { "$t : no results yet"; continue }
    $liv = $rows | Where-Object { $_.liver_lesion_gt_ml -gt 0 }
    $c22 = $liv | Where-Object { $cohort[$_.cv_id] -eq 'C22' }
    $c25 = $liv | Where-Object { $cohort[$_.cv_id] -eq 'C25' }
    $pan = $rows | Where-Object { $_.pancreatic_lesion_gt_ml -gt 0 }
    "$t ($($rows.Count) scans)"
    "   liver lesion Dice, scans with lesion : $(Stat ($liv | ForEach-Object { $_.liver_lesion_dice }))"
    "      C22 : $(Stat ($c22 | ForEach-Object { $_.liver_lesion_dice }))   C25 liver mets : $(Stat ($c25 | ForEach-Object { $_.liver_lesion_dice }))"
    "   liver $(Detect $rows 'liver_lesion')"
    if ($pan) { "   pancreatic lesion Dice : $(Stat ($pan | ForEach-Object { $_.pancreatic_lesion_dice }))   $(Detect ($rows | Where-Object { $null -ne $_.pancreatic_lesion_gt_ml }) 'pancreatic_lesion')" }
}

"===== RepConTUR ($RepJob)"
$rr = Get-Jsonl "$R/seg/$RepJob/metrics_R_gpu0.jsonl"
if ($rr.Count) {
    foreach ($mode in 'RES', 'GSEG') {
        foreach ($tg in 'liver tumor', 'pancreatic tumor') {
            $x = $rr | Where-Object { $_.mode -eq $mode -and $_.target -eq $tg -and $_.gt_vox -gt 0 }
            if ($x) { "   $mode / $tg (scans with lesion): $(Stat ($x | ForEach-Object { $_.dice }))" }
        }
    }
    "   scans processed: $(($rr.cv_id | Sort-Object -Unique).Count)"
} else { "   no results yet" }

"===== Stage 3 + models ($PipeJob)"
foreach ($p in 'expert/summary.json', 'results/summary.json', 'best_auto_model.json') {
    $f = Join-Path $tmp ($p -replace '/', '_')
    & $aws s3 cp "$R/liver/pipeline/$PipeJob/$p" $f --region ap-northeast-2 --only-show-errors 2>$null
    if (Test-Path $f) { "--- $p"; Get-Content $f -Raw } else { "--- $p : not yet" }
}
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
