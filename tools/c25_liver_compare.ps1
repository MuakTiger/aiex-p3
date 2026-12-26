# Liver-lesion results on C25 (pancreatic cancer) test scans only, using the teammate's definitions
# (positive = any expert liver lesion; detected = prediction > 0.1 mL; size bins <1, 1-5, 5-20, 20-100, >=100 mL),
# so our models can be read next to the teammate's (a)/(b) experiment. Different patient split: not a paired comparison.
$dir = Join-Path $PSScriptRoot '..\build\results\seg_metrics'
$cohort = @{}; Import-Csv (Join-Path $PSScriptRoot '..\build\split\scans.csv') | ForEach-Object { $cohort[$_.cv_id] = $_.cohort }
foreach ($m in 'T1', 'T2', 'T3', 'T4', 'T2L', 'T3L') {
    $files = Get-ChildItem $dir -Filter "metrics_${m}_gpu*.jsonl" -ErrorAction SilentlyContinue
    if (-not $files) { "$m : no metrics file"; continue }
    $rows = $files | ForEach-Object { Get-Content $_.FullName } | Where-Object { $_.Trim() } | ForEach-Object { ($_ -replace '\bNaN\b', 'null') | ConvertFrom-Json } |
        Where-Object { $cohort[$_.cv_id] -eq 'C25' -and $null -ne $_.liver_lesion_gt_ml }
    $pos = @($rows | Where-Object { [double]$_.liver_lesion_gt_ml -gt 0 })
    $neg = @($rows | Where-Object { [double]$_.liver_lesion_gt_ml -eq 0 })
    $d = @($pos | ForEach-Object { if ($null -ne $_.liver_lesion_dice) { [double]$_.liver_lesion_dice } else { 0.0 } } | Sort-Object)
    $sens = @($pos | Where-Object { [double]$_.liver_lesion_pred_ml -gt 0.1 }).Count / [Math]::Max(1, $pos.Count)
    $spec = @($neg | Where-Object { [double]$_.liver_lesion_pred_ml -le 0.1 }).Count / [Math]::Max(1, $neg.Count)
    $bins = foreach ($b in @(@(0, 1), @(1, 5), @(5, 20), @(20, 100), @(100, 1e9))) {
        $x = @($pos | Where-Object { [double]$_.liver_lesion_gt_ml -gt $b[0] -and [double]$_.liver_lesion_gt_ml -le $b[1] })
        $dx = ($x | ForEach-Object { if ($null -ne $_.liver_lesion_dice) { [double]$_.liver_lesion_dice } else { 0.0 } } | Measure-Object -Average).Average
        $det = @($x | Where-Object { [double]$_.liver_lesion_pred_ml -gt 0.1 }).Count
        '{0}:{1:0.00}({2}/{3})' -f $(if ($b[1] -gt 1e8) { '>=100' } else { "<=$($b[1])" }), $dx, $det, $x.Count
    }
    "{0,-4} pos {1,3} neg {2,3} | Dice mean {3:0.000} median {4:0.000} | sens {5:0.000} spec {6:0.000} | {7}" -f `
        $m, $pos.Count, $neg.Count, ($d | Measure-Object -Average).Average, $d[[int]($d.Count / 2)], $sens, $spec, ($bins -join '  ')
}
