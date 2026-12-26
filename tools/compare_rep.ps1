# RepConTUR (R1 = CT only, R2 = CT + report) vs T1-T4 on the same test scans.
# RepConTUR Dice is computed on its own 1 mm RAS grid, T1-T4 on the native grid (small differences expected).
param([string]$SegJob = 'p3t03-liver-seg-1221-1338', [string]$RepJob = 'p3t03-liver-repcontur-1221-1420')
$aws = 'aws'
$R = 's3://<S3_BUCKET>/students/P3_PROJECT/aws-p3-team03/02_results/seg'
$tmp = Join-Path $env:TEMP 'p3cmprep'
New-Item -ItemType Directory -Force $tmp | Out-Null
& $aws s3 cp "$R/$RepJob/summary.json" "$tmp\rep_summary.json" --region ap-northeast-2 --only-show-errors
"=== RepConTUR job summary"; Get-Content "$tmp\rep_summary.json"
& $aws s3 cp "$R/$RepJob/metrics_R_gpu0.jsonl" "$tmp\rep.jsonl" --region ap-northeast-2 --only-show-errors
$rep = Get-Content "$tmp\rep.jsonl" | Where-Object { $_.Trim() } | ForEach-Object { ($_ -replace '\bNaN\b', 'null') | ConvertFrom-Json }
$files = @{ T1 = 'metrics_T1_gpu3.jsonl'; T2 = 'metrics_T2_gpu0.jsonl'; T3 = 'metrics_T3_gpu1.jsonl'; T4 = 'metrics_T4_gpu2.jsonl' }
$TM = @{}
foreach ($mk in $files.Keys) {
    & $aws s3 cp "$R/$SegJob/pred/$($files[$mk])" "$tmp\$mk.jsonl" --region ap-northeast-2 --only-show-errors
    $TM[$mk] = @{}; Get-Content "$tmp\$mk.jsonl" | ForEach-Object { ($_ -replace '\bNaN\b', 'null') | ConvertFrom-Json } | ForEach-Object { $TM[$mk][$_.cv_id] = $_ }
}
foreach ($spec in @(@('liver tumor', 'liver_lesion', @('T1', 'T2', 'T3', 'T4')), @('pancreatic tumor', 'pancreatic_lesion', @('T1', 'T4')))) {
    $target, $org, $models = $spec
    $R1 = @{}; $R2 = @{}
    $rep | Where-Object { $_.target -eq $target -and $null -ne $_.gt_vox } | ForEach-Object { if ($_.mode -eq 'RES') { $R1[$_.cv_id] = $_ } else { $R2[$_.cv_id] = $_ } }
    $ids = @($R1.Keys | Where-Object { $R2.ContainsKey($_) -and $TM['T1'].ContainsKey($_) })
    $pos = @($ids | Where-Object { [double]$R1[$_].gt_vox -gt 0 })
    $neg = @($ids | Where-Object { [double]$R1[$_].gt_vox -eq 0 })
    "=== $target : same scans, with lesion n=$($pos.Count), without lesion n=$($neg.Count)"
    $rows = @()
    foreach ($m in @('R1', 'R2') + $models) {
        if ($m -like 'R*') {
            $src = if ($m -eq 'R1') { $R1 } else { $R2 }
            $d = @($pos | ForEach-Object { if ($null -ne $src[$_].dice) { [double]$src[$_].dice } else { 0.0 } })
            $inter = ($pos | ForEach-Object { [double]$src[$_].dice * ([double]$src[$_].pred_vox + [double]$src[$_].gt_vox) / 2 } | Measure-Object -Sum).Sum
            $sp = ($pos | ForEach-Object { [double]$src[$_].pred_vox } | Measure-Object -Sum).Sum
            $sg = ($pos | ForEach-Object { [double]$src[$_].gt_vox } | Measure-Object -Sum).Sum
            $fp = @($neg | Where-Object { [double]$src[$_].pred_vox -ge 1000 }).Count
        } else {
            $src = $TM[$m]
            $d = @($pos | ForEach-Object { $r = $src[$_]; if ($r -and $null -ne $r."${org}_dice") { [double]$r."${org}_dice" } else { 0.0 } })
            $inter = ($pos | ForEach-Object { $r = $src[$_]; [double]$r."${org}_dice" * ([double]$r."${org}_pred_ml" + [double]$r."${org}_gt_ml") / 2 } | Measure-Object -Sum).Sum
            $sp = ($pos | ForEach-Object { [double]$src[$_]."${org}_pred_ml" } | Measure-Object -Sum).Sum
            $sg = ($pos | ForEach-Object { [double]$src[$_]."${org}_gt_ml" } | Measure-Object -Sum).Sum
            $fp = @($neg | Where-Object { [double]$src[$_]."${org}_pred_ml" -ge 1 }).Count
        }
        $s = $d | Sort-Object
        $rows += [pscustomobject]@{ model = $m; dice_mean = '{0:0.000}' -f ($d | Measure-Object -Average).Average
            dice_median = '{0:0.000}' -f $s[[int]($s.Count / 2)]; pooled = '{0:0.000}' -f (2 * $inter / ($sp + $sg))
            vol_ratio = '{0:0.00}' -f ($sp / $sg); 'fp>=1mL' = "$fp/$($neg.Count)" }
    }
    $rows | Format-Table -AutoSize | Out-String -Width 160
}
Remove-Item -Recurse -Force $tmp

