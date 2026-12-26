# Download result summaries into build/results/ and print running-job log tails.
$aws = 'aws'
$R = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results'
$out = Join-Path $PSScriptRoot '..\build\results'
New-Item -ItemType Directory -Force $out | Out-Null
function Get($uri, $name) {
    & $aws s3 cp $uri (Join-Path $out $name) --region ap-northeast-2 --only-show-errors 2>$null | Out-Null
}
Get "$R/liver/pipeline/p3t03-liver-pipeline-1221-1754/expert/summary.json" 'stage3_expert_summary_v2.json'
Get "$R/liver/pipeline/p3t03-liver-pipeline-1221-1754/T2/summary.json" 'stage3_T2_summary.json'
Get "$R/liver/pipeline/p3t03-liver-pipeline-1221-1754/best_auto_model.json" 'best_auto_model.json'
& $aws s3 cp "$R/liver/pipeline/p3t03-liver-pipeline-1221-1754/results/" (Join-Path $out 'model_v2') --recursive --exclude '*' --include '*.json' --include '*.png' --region ap-northeast-2 --only-show-errors 2>$null | Out-Null
Get "$R/seg/p3t03-liver-postproc-1221-1655/postproc_summary.json" 'postproc_summary.json'
Get "$R/seg/p3t03-liver-repcontur-1221-1420/summary.json" 'repcontur_summary.json'
Get "$R/seg/p3t03-liver-repcontur-1221-1420/metrics_R_gpu0.jsonl" 'seg_metrics\metrics_R_gpu0.jsonl'
"downloaded:"; Get-ChildItem $out -Recurse -File | Where-Object { $_.LastWriteTime -gt (Get-Date).AddMinutes(-5) } | ForEach-Object { "  $($_.FullName.Substring($out.Length))" }
foreach ($j in 'p3t03-liver-seglong-1221-1824', 'p3t03-liver-repconturmasks-1221-1843', 'p3t03-liver-futuremask-1221-1852', 'p3t03-liver-followup-1221-1853') {
    "--- $j"
    $s = & $aws logs describe-log-streams --region ap-northeast-2 --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix $j --query 'logStreams[0].logStreamName' --output text 2>&1
    $ev = & $aws logs get-log-events --region ap-northeast-2 --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name "$s" --limit 300 --query 'events[].message' --output text 2>&1
    $m = ("$ev" -replace '[\u2580-\u259F]', '#') -split "`t" | Where-Object { $_ -match 'Epoch time|epoch \d+ val|s/case|patients|exported|Traceback|Error|DONE|finished|downloaded|SUMMARY|FM_RESULTS|^\d\d:\d\d' }
    $m | Select-Object -Last 4 | ForEach-Object { "  " + $_.Substring(0, [Math]::Min(200, $_.Length)) }
}
