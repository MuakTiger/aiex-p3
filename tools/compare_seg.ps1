# Side-by-side comparison of T1-T4 on test scans: Dice, recall/precision, size and phase strata, detection,
# false-positive volume on lesion-free scans. Uses build/analysis/t1_breakdown.csv for strata columns.
param([string]$SegJob = 'p3t03-liver-seg-1221-1338')
$aws = 'aws'
$dir = Join-Path $PSScriptRoot '..\build\results\seg_metrics'
New-Item -ItemType Directory -Force $dir | Out-Null
foreach ($t in 'T1', 'T2', 'T3', 'T4') { foreach ($g in 0..3) {
    $f = Join-Path $dir "metrics_${t}_gpu$g.jsonl"
    if (-not (Test-Path $f)) {
        Start-Process -FilePath $aws -ArgumentList 's3', 'cp', "s3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results/seg/$SegJob/pred/metrics_${t}_gpu$g.jsonl", $f, '--region', 'ap-northeast-2', '--only-show-errors' -NoNewWindow -Wait -RedirectStandardError (Join-Path $dir 'err.txt')
    } } }
$strata = @{}; Import-Csv (Join-Path $PSScriptRoot '..\build\analysis\t1_breakdown.csv') | ForEach-Object { $strata[$_.cv_id] = $_ }
$scan = @{}; Import-Csv (Join-Path $PSScriptRoot '..\build\split\scans.csv') | Where-Object { $_.test_eval -eq '1' } | ForEach-Object { $scan[$_.cv_id] = $_ }
$M = @{}
foreach ($t in 'T1', 'T2', 'T3', 'T4') {
    $M[$t] = @{}
    Get-ChildItem $dir -Filter "metrics_${t}_gpu*.jsonl" | ForEach-Object { Get-Content $_.FullName } | Where-Object { $_.Trim() } |
        ForEach-Object { $r = $_ -replace '\bNaN\b', 'null' | ConvertFrom-Json; $M[$t][$r.cv_id] = $r }
}
function S($v) { $v = @($v | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ } | Sort-Object); if (-not $v.Count) { return '   -          ' }; '{0,3} {1,5:N3} {2,5:N3}' -f $v.Count, ($v | Measure-Object -Average).Average, $v[[int]($v.Count / 2)] }
function Parts($r, $organ) {
    $d = $r."${organ}_dice"; $p = [double]$r."${organ}_pred_ml"; $g = [double]$r."${organ}_gt_ml"
    if ($null -eq $d) { return $null }
    $tp = [double]$d * ($p + $g) / 2
    [pscustomobject]@{ dice = [double]$d; rec = $(if ($g -gt 0) { $tp / $g }); prec = $(if ($p -gt 0) { $tp / $p }); ratio = $(if ($g -gt 0) { $p / $g }) }
}
function Row($label, $ids, $organ = 'liver_lesion') {
    $cells = foreach ($t in 'T1', 'T2', 'T3', 'T4') { S ($ids | ForEach-Object { $x = $M[$t][$_]; if ($x) { (Parts $x $organ).dice } }) }
    '{0,-24} | {1} | {2} | {3} | {4}' -f $label, $cells[0], $cells[1], $cells[2], $cells[3]
}
$pos = @($M['T1'].Values | Where-Object { $_.liver_lesion_gt_ml -gt 0 } | ForEach-Object { $_.cv_id })
'{0,-24} | {1,-14} | {2,-14} | {3,-14} | {4,-14}' -f 'liver lesion Dice', 'T1  n mean med', 'T2', 'T3', 'T4'
Row 'all scans with lesion' $pos
Row 'C22 (HCC)' ($pos | Where-Object { $scan[$_].cohort -eq 'C22' })
Row 'C25 (liver mets)' ($pos | Where-Object { $scan[$_].cohort -eq 'C25' })
Row 'GT < 5 mL' ($pos | Where-Object { [double]$M['T1'][$_].liver_lesion_gt_ml -lt 5 })
Row 'GT 5-50 mL' ($pos | Where-Object { $v = [double]$M['T1'][$_].liver_lesion_gt_ml; $v -ge 5 -and $v -lt 50 })
Row 'GT >= 50 mL' ($pos | Where-Object { [double]$M['T1'][$_].liver_lesion_gt_ml -ge 50 })
Row 'portal venous' ($pos | Where-Object { $strata[$_].phase -eq 'portal_venous' })
Row 'arterial late' ($pos | Where-Object { $strata[$_].phase -eq 'arterial_late' })
Row 'arterial early' ($pos | Where-Object { $strata[$_].phase -eq 'arterial_early' })
Row 'treatment word' ($pos | Where-Object { $strata[$_].tx -eq 'True' })
Row 'no treatment word' ($pos | Where-Object { $strata[$_].tx -eq 'False' })
''
'recall / precision / pred:GT volume (median over scans with lesion)'
foreach ($t in 'T1', 'T2', 'T3', 'T4') {
    $p = $pos | ForEach-Object { $x = $M[$t][$_]; if ($x) { Parts $x 'liver_lesion' } }
    '{0}: recall {1} | precision {2} | volume ratio {3}' -f $t, (S $p.rec), (S $p.prec), (S $p.ratio)
}
''
'detection (lesion > 0.5 mL) and false positives on the 167 lesion-free scans'
foreach ($t in 'T1', 'T2', 'T3', 'T4') {
    $all = $M[$t].Values
    $tp = @($all | Where-Object { $_.liver_lesion_gt_ml -gt 0.5 -and $_.liver_lesion_pred_ml -gt 0.5 }).Count
    $fn = @($all | Where-Object { $_.liver_lesion_gt_ml -gt 0.5 -and $_.liver_lesion_pred_ml -le 0.5 }).Count
    $neg = @($all | Where-Object { $_.liver_lesion_gt_ml -le 0.5 })
    $fp = @($neg | Where-Object { $_.liver_lesion_pred_ml -gt 0.5 }).Count
    '{0}: sensitivity {1:N3} | specificity {2:N3} | FP volume on lesion-free scans (n mean median mL) {3}' -f $t, ($tp / [math]::Max(1, $tp + $fn)), (($neg.Count - $fp) / [math]::Max(1, $neg.Count)), (S ($neg | ForEach-Object { $_.liver_lesion_pred_ml }))
}
''
'pancreatic lesion (C25 scans with pancreatic GT)'
$pp = @($M['T1'].Values | Where-Object { $_.pancreatic_lesion_gt_ml -gt 0 } | ForEach-Object { $_.cv_id })
foreach ($t in 'T1', 'T4') {
    $p = $pp | ForEach-Object { $x = $M[$t][$_]; if ($x) { Parts $x 'pancreatic_lesion' } }
    '{0}: Dice {1} | recall {2} | precision {3} | volume ratio {4}' -f $t, (S $p.dice), (S $p.rec), (S $p.prec), (S $p.ratio)
}
