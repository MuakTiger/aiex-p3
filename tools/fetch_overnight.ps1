# Download overnight result files into build/results/.
$aws = 'aws'
$R = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results'
$out = Join-Path $PSScriptRoot '..\build\results'
New-Item -ItemType Directory -Force $out | Out-Null
$files = @(
    @("$R/seg/p3t03-liver-seglong-1221-1824/seg_summary.json", 'seglong_seg_summary.json'),
    @("$R/liver/extras/p3t03-liver-extras-1221-2039/ensemble_summary.json", 'ensemble_summary.json'),
    @("$R/liver/extras/p3t03-liver-extras-1221-2039/label_quality.json", 'label_quality.json'),
    @("$R/liver/futuremask/p3t03-liver-futuremask-1221-1852/fm_results.json", 'fm_results.json'),
    @("$R/seg/p3t03-liver-repconturmasks-1221-1843/summary.json", 'repconturmasks_summary.json')
)
foreach ($f in $files) { & $aws s3 cp $f[0] (Join-Path $out $f[1]) --region ap-northeast-2 --only-show-errors 2>&1 | ForEach-Object { "  $_" } }
"--- futuremask outputs"
& $aws s3 ls "$R/liver/futuremask/p3t03-liver-futuremask-1221-1852/" --region ap-northeast-2 2>&1 | Select-Object -First 20 | ForEach-Object { "  $_" }
"--- seglong pred folders"
& $aws s3 ls "$R/seg/p3t03-liver-seglong-1221-1824/pred/" --region ap-northeast-2 2>&1 | ForEach-Object { "  $_" }
"--- repconturmasks metrics"
& $aws s3 cp "$R/seg/p3t03-liver-repconturmasks-1221-1843/metrics_R_gpu0.jsonl" (Join-Path $out 'seg_metrics\metrics_R1_gpu0.jsonl') --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null
foreach ($g in 1..3) { & $aws s3 cp "$R/seg/p3t03-liver-repconturmasks-1221-1843/metrics_R_gpu$g.jsonl" (Join-Path $out "seg_metrics\metrics_R1_gpu$g.jsonl") --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null }
foreach ($t in 'T2L', 'T3L') { foreach ($g in 0..3) { & $aws s3 cp "$R/seg/p3t03-liver-seglong-1221-1824/pred/metrics_${t}_gpu$g.jsonl" (Join-Path $out "seg_metrics\metrics_${t}_gpu$g.jsonl") --region ap-northeast-2 --only-show-errors 2>&1 | Out-Null } }
"done"
