# Download the 12-22 rerun results (fixed R1 masks, T4L, ensembles, experiment 5 with R1) into build/results/,
# then rebuild the tables:  .\tools\fetch_rerun.ps1 ; .\tools\build_results.ps1
# Missing files (job still running) are skipped; the tables keep the older numbers for those rows.
$aws = 'aws'
$R = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results'
$out = Join-Path $PSScriptRoot '..\build\results'
$r1 = 'p3t03-liver-repconturmasks-1222-1020'; $t4l = 'p3t03-liver-seglong-t4l-1222-1020'
$ens = 'p3t03-liver-extras-1222-1021'; $ens4 = 'p3t03-liver-extras-1222-1022'; $fu = 'p3t03-liver-followup-1222-1022'
$st = 'p3t03-liver-stats-1222-1049'; $stf = 'p3t03-liver-stats-final-1222-1059'; $demo = 'p3t03-liver-demo-1222-1054'
New-Item -ItemType Directory -Force (Join-Path $out 'rerun'), (Join-Path $out 'followup_R1') | Out-Null
function Get1($src, $dst) {
    & $aws s3 cp $src $dst --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null
    "{0,-8} {1}" -f $(if (Test-Path $dst) { 'ok' } else { 'missing' }), ($src -replace '^.*02_results/', '')
}
Get1 "$R/liver/extras/$ens/ensemble_summary.json" (Join-Path $out 'rerun\ensemble_summary.json')
Get1 "$R/liver/extras/$ens4/ensemble_t4l_summary.json" (Join-Path $out 'rerun\ensemble_t4l_summary.json')
Get1 "$R/seg/$t4l/seg_summary.json" (Join-Path $out 'rerun\seglong_t4l_seg_summary.json')
Get1 "$R/seg/$r1/summary.json" (Join-Path $out 'rerun\repconturmasks_summary.json')
foreach ($f in 'exp5_auto_masks.json', 'summary.json') { Get1 "$R/liver/followup/$fu/results_R1/$f" (Join-Path $out "followup_R1\$f") }
Get1 "$R/liver/followup/$fu/R1/summary.json" (Join-Path $out 'followup_R1\stage3_R1_summary.json')
foreach ($g in 0..3) { & $aws s3 cp "$R/seg/$r1/metrics_R_gpu$g.jsonl" (Join-Path $out "rerun\metrics_R1fix_gpu$g.jsonl") --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null }
"R1 metrics files: $(@(Get-ChildItem (Join-Path $out 'rerun') -Filter 'metrics_R1fix_gpu*.jsonl' -ErrorAction SilentlyContinue).Count)"
# statistics: the final pass replaces the first pass once it exists
New-Item -ItemType Directory -Force (Join-Path $out 'stats\figures') | Out-Null
foreach ($j in $st, $stf) {
    Get1 "$R/liver/stats/$j/stats.json" (Join-Path $out "stats\$j.json")
    & $aws s3 cp "$R/liver/stats/$j/figures/" (Join-Path $out "stats\figures_$j") --recursive --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null
}
$best = if (Test-Path (Join-Path $out "stats\$stf.json")) { $stf } else { $st }
if (Test-Path (Join-Path $out "stats\$best.json")) {
    Copy-Item (Join-Path $out "stats\$best.json") (Join-Path $out 'stats\stats.json') -Force
    if (Test-Path (Join-Path $out "stats\figures_$best")) { Copy-Item (Join-Path $out "stats\figures_$best\*") (Join-Path $out 'stats\figures') -Force }
    "stats.json <- $best"
}
# viewer bundle with T4L masks (local only, licensed data): replaces web/data/ files when the job is done
$bundle = "$R/liver/demo/$demo/demo_bundle/"
$probe = & $aws sagemaker describe-training-job --training-job-name $demo --region ap-northeast-2 --query TrainingJobStatus --output text 2>&1
if ("$probe".Trim() -eq 'Completed') {
    & $aws s3 cp $bundle (Join-Path $PSScriptRoot '..\web\data') --recursive --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null
    "viewer bundle updated from $demo"
} else { "viewer bundle: $demo is $probe" }

# false-positive cause analysis (T3L+pp, test scans)
New-Item -ItemType Directory -Force (Join-Path $out 'fpcheck') | Out-Null
Get1 "$R/liver/fpcheck/p3t03-liver-fpcheck-1222-1807/fp_summary.json" (Join-Path $out 'fpcheck\fp_summary.json')
