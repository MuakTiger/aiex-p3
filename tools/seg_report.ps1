# Test-set comparison of T1-T4 (427 test scans), split by whether the scan has an expert lesion.
param([string]$Job = 'p3t03-liver-seg-1221-1338')
$aws = 'aws'
$b = "s3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results/seg/$Job/pred"
$tmp = Join-Path $env:TEMP 'p3segrep'
New-Item -ItemType Directory -Force $tmp | Out-Null
$files = @{ T1 = 'metrics_T1_gpu3.jsonl'; T2 = 'metrics_T2_gpu0.jsonl'; T3 = 'metrics_T3_gpu1.jsonl'; T4 = 'metrics_T4_gpu2.jsonl' }
function Summ($rows, $organ) {
    $g = "${organ}_gt_ml"; $p = "${organ}_pred_ml"; $d = "${organ}_dice"
    $pos = @($rows | Where-Object { $null -ne $_.$g -and [double]$_.$g -gt 0 -and $null -ne $_.$d })
    $neg = @($rows | Where-Object { $null -ne $_.$g -and [double]$_.$g -eq 0 })
    if (-not $pos.Count) { return $null }
    $dice = @($pos | ForEach-Object { [double]$_.$d } | Sort-Object)
    $inter = ($pos | ForEach-Object { [double]$_.$d * ([double]$_.$p + [double]$_.$g) / 2 } | Measure-Object -Sum).Sum
    $sp = ($pos | Measure-Object -Property $p -Sum).Sum; $sg = ($pos | Measure-Object -Property $g -Sum).Sum
    $bins = foreach ($lim in @(@(0, 5), @(5, 20), @(20, 100), @(100, 1e9))) {
        $x = @($pos | Where-Object { [double]$_.$g -ge $lim[0] -and [double]$_.$g -lt $lim[1] } | ForEach-Object { [double]$_.$d })
        '{0:0.00}' -f ($x | Measure-Object -Average).Average
    }
    [pscustomobject]@{
        n_pos = $pos.Count; dice_mean = '{0:0.000}' -f ($dice | Measure-Object -Average).Average
        dice_median = '{0:0.000}' -f $dice[[int]($dice.Count / 2)]; pooled = '{0:0.000}' -f (2 * $inter / ($sp + $sg))
        vol_ratio = '{0:0.00}' -f ($sp / $sg); missed = @($pos | Where-Object { [double]$_.$p -lt 0.1 }).Count
        n_neg = $neg.Count; fp_1ml = @($neg | Where-Object { [double]$_.$p -ge 1 }).Count
        'by_size(<5|5-20|20-100|>=100)' = $bins -join ' | '
    }
}
foreach ($organ in 'liver_lesion', 'pancreatic_lesion') {
    "=== $organ"
    $out = foreach ($t in 'T1', 'T2', 'T3', 'T4') {
        & $aws s3 cp "$b/$($files[$t])" "$tmp\$t.jsonl" --region ap-northeast-2 --only-show-errors 2>$null
        if (-not (Test-Path "$tmp\$t.jsonl")) { continue }
        $rows = Get-Content "$tmp\$t.jsonl" | ForEach-Object { ($_ -replace '\bNaN\b', 'null') | ConvertFrom-Json }
        $s = Summ $rows $organ
        if ($s) { $s | Add-Member -NotePropertyName model -NotePropertyValue $t -PassThru }
    }
    $out | Select-Object model, n_pos, dice_mean, dice_median, pooled, vol_ratio, missed, n_neg, fp_1ml, 'by_size(<5|5-20|20-100|>=100)' | Format-Table -AutoSize | Out-String -Width 220
}
Remove-Item -Recurse -Force $tmp
