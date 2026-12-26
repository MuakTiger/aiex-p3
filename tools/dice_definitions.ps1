# Same predictions, different Dice definitions (per-scan mean/median, pooled "global" Dice, large lesions only).
param([string]$RepJob = 'p3t03-liver-repcontur-1221-1420')
$aws = 'aws'
$dir = Join-Path $PSScriptRoot '..\build\results\seg_metrics'
$rf = Join-Path $dir 'metrics_R_gpu0.jsonl'
Start-Process -FilePath $aws -ArgumentList 's3', 'cp', "s3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results/seg/$RepJob/metrics_R_gpu0.jsonl", $rf, '--region', 'ap-northeast-2', '--only-show-errors' -NoNewWindow -Wait
function Rows($pattern) { Get-ChildItem $dir -Filter $pattern | ForEach-Object { Get-Content $_.FullName } | Where-Object { $_.Trim() } | ForEach-Object { $_ -replace '\bNaN\b', 'null' | ConvertFrom-Json } }
function Report($name, $items) {
    # items: objects with d (dice), p (pred volume), g (gt volume) in any consistent unit
    $pos = @($items | Where-Object { $_.g -gt 0 -and $null -ne $_.d })
    $all = @($items | Where-Object { $null -ne $_.p -and $null -ne $_.g })
    $big = @($pos | Where-Object { $_.gml -ge 10 })
    $med = { param($a) $s = @($a | Sort-Object); if ($s.Count) { $s[[int]($s.Count / 2)] } else { $null } }
    $tp = ($pos | ForEach-Object { $_.d * ($_.p + $_.g) / 2 } | Measure-Object -Sum).Sum
    $pg = ($pos | ForEach-Object { $_.p + $_.g } | Measure-Object -Sum).Sum
    $tpa = ($all | ForEach-Object { if ($null -ne $_.d) { $_.d * ($_.p + $_.g) / 2 } else { 0 } } | Measure-Object -Sum).Sum
    $pga = ($all | ForEach-Object { $_.p + $_.g } | Measure-Object -Sum).Sum
    '{0,-22} per-scan mean {1:N3} | median {2:N3} | pooled (lesion scans) {3:N3} | pooled (all scans) {4:N3} | per-scan mean, GT>=10 mL {5:N3} (n={6})' -f `
        $name, ($pos.d | Measure-Object -Average).Average, (& $med $pos.d), (2 * $tp / $pg), (2 * $tpa / $pga), ($big.d | Measure-Object -Average).Average, $big.Count
}
foreach ($t in 'T1', 'T2', 'T3', 'T4') {
    $items = Rows "metrics_${t}_gpu*.jsonl" | ForEach-Object {
        [pscustomobject]@{ d = $(if ($null -ne $_.liver_lesion_dice) { [double]$_.liver_lesion_dice }); p = [double]$_.liver_lesion_pred_ml; g = [double]$_.liver_lesion_gt_ml; gml = [double]$_.liver_lesion_gt_ml } }
    Report "$t liver lesion" $items
}
$rr = Rows 'metrics_R_gpu0.jsonl'
foreach ($mode in 'RES', 'GSEG') {
    $items = $rr | Where-Object { $_.mode -eq $mode -and $_.target -eq 'liver tumor' } | ForEach-Object {
        [pscustomobject]@{ d = $(if ($null -ne $_.dice) { [double]$_.dice }); p = [double]$_.pred_vox; g = [double]$_.gt_vox; gml = [double]$_.gt_vox / 1000 } }
    Report "RepConTUR $mode liver" $items
}
