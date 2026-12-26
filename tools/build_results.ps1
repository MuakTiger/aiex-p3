# Build the final result tables from the downloaded summaries (build/results/*) into
#   web/data/results.json   (read by the local 3D viewer, "결과 표" tab)
#   docs/results_tables.md  (tables referenced from docs/results.md)
# One table definition feeds both outputs. Re-run after new results arrive:
#   .\tools\build_results.ps1
# Saved as UTF-8 with BOM: Windows PowerShell 5.1 misreads Korean text in BOM-less UTF-8 scripts.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$B = Join-Path $root 'build\results'
$webData = Join-Path $root 'web\data'
New-Item -ItemType Directory -Force $webData | Out-Null
$inv = [Globalization.CultureInfo]::InvariantCulture

function J($f) {
    $p = Join-Path $B $f
    if (-not (Test-Path $p)) { Write-Warning "missing $f"; return $null }
    ((Get-Content $p -Raw -Encoding UTF8) -replace '\bNaN\b', 'null') | ConvertFrom-Json
}
function F($x, $d = 3) { if ($null -eq $x) { '-' } else { ([double]$x).ToString('0.' + ('0' * $d), $inv) } }
function CI($a) { if ($null -eq $a -or @($a).Count -lt 2) { '' } else { ' [' + (F $a[0] 2) + ', ' + (F $a[1] 2) + ']' } }

$ens = J 'ensemble_summary.json'; $pp = J 'postproc_summary.json'
$fu = J 'followup_T3L\summary.json'; if (-not $fu) { $fu = J 'model_v2\summary.json' }
$v2 = J 'model_v2\summary.json'
$lq = J 'label_quality.json'; $fm = J 'fm_results.json'
$st3e = J 'stage3_expert_summary_v2.json'; $st3a = J 'followup_T3L\stage3_T3L_summary.json'
$exp5T3L = J 'followup_T3L\exp5_auto_masks.json'
# 12-22 reruns (tools/fetch_rerun.ps1); absent until those jobs finish
function JQ($f) { if (Test-Path (Join-Path $B $f)) { J $f } }
$ensR = JQ 'rerun\ensemble_summary.json'; $ens4 = JQ 'rerun\ensemble_t4l_summary.json'; $exp5R1 = JQ 'followup_R1\exp5_auto_masks.json'
$r1ok = [bool]($ensR -and $ensR.R1 -and $ensR.R1.dice_mean_pos -gt 0.3)   # 0.02 before the grid fix
function Best($rows, $col) { $b = $null; $bv = -1; foreach ($x in $rows) { $v = 0.0; if ([double]::TryParse($x[$col], [Globalization.NumberStyles]::Float, $inv, [ref]$v) -and $v -gt $bv) { $bv = $v; $b = $x[0] } }; $b }

$tables = New-Object System.Collections.ArrayList
function T($id, $title, $note, $cols, $rows, $hl) {
    [void]$tables.Add([ordered]@{ id = $id; title = $title; note = $note; columns = @($cols); rows = @($rows); highlight = @($hl) })
}

# ---------------------------------------------------------------- 1. liver lesion segmentation
# RepConTUR on its own 1 mm grid, same positive/negative split (GT > 0.5 mL = 500 voxels at 1 mm)
$rows = Get-ChildItem (Join-Path $B 'seg_metrics') -Filter 'metrics_R_gpu*.jsonl' -ErrorAction SilentlyContinue |
    ForEach-Object { Get-Content $_.FullName } | Where-Object { $_.Trim() } | ForEach-Object { ($_ -replace '\bNaN\b', 'null') | ConvertFrom-Json }
function RepStats($mode, $target) {
    $x = @($rows | Where-Object { $_.mode -eq $mode -and $_.target -eq $target })
    $pos = @($x | Where-Object { $_.gt_vox -gt 500 -and $null -ne $_.dice }); $neg = @($x | Where-Object { $_.gt_vox -le 500 })
    if (-not $pos.Count) { return $null }
    $d = @($pos | ForEach-Object { [double]$_.dice } | Sort-Object)
    $med = if ($d.Count % 2) { $d[($d.Count - 1) / 2] } else { ($d[$d.Count / 2 - 1] + $d[$d.Count / 2]) / 2 }
    $tp = ($pos | ForEach-Object { $_.dice * ($_.pred_vox + $_.gt_vox) / 2 } | Measure-Object -Sum).Sum
    $pg = ($pos | ForEach-Object { $_.pred_vox + $_.gt_vox } | Measure-Object -Sum).Sum
    [pscustomobject]@{ dice_mean_pos = ($d | Measure-Object -Average).Average; dice_median_pos = $med; pooled_dice_pos = 2 * $tp / $pg
        sens = (@($pos | Where-Object { $_.pred_vox -gt 500 }).Count) / $pos.Count
        spec = $(if ($neg.Count) { (@($neg | Where-Object { $_.pred_vox -le 500 }).Count) / $neg.Count } else { $null }); n_pos = $pos.Count; n_neg = $neg.Count }
}
$segDefs = @(
    @('T1', 'AtlasNet-Tumors 그대로', $pp.'T1/liver/none'),
    @('T1+pp', 'T1 + 후처리', $pp.'T1/liver/organ+min0.5'),
    @('T2', 'nnU-Net 처음부터, 100 ep', $ens.T2),
    @('T2+pp', 'T2 + 후처리', $ens.T2_pp),
    @('T3', 'AtlasNet 미세조정, lr 1e-2, 100 ep', $pp.'T3/liver/none'),
    @('T3+pp', 'T3 + 후처리', $pp.'T3/liver/organ+min0.5'),
    @('T4', 'AtlasNet 미세조정 간+췌장, 100 ep', $pp.'T4/liver/none'),
    @('T4+pp', 'T4 + 후처리', $pp.'T4/liver/organ+min0.5'),
    @('T2L', '처음부터, 500 ep (T2 이어서)', $ens.T2L),
    @('T2L+pp', 'T2L + 후처리', $ens.T2L_pp),
    @('T3L', 'AtlasNet 미세조정, lr 1e-3, 500 ep', $ens.T3L),
    @('T3L+pp', 'T3L + 후처리', $ens.T3L_pp),
    @('R1', 'RepConTUR CT만 (자체 1 mm 격자)', (RepStats 'RES' 'liver tumor')),
    @('R2', 'RepConTUR CT+판독문 (자체 1 mm 격자)', (RepStats 'GSEG' 'liver tumor'))
)
if ($r1ok) {
    $segDefs += , @('R1 원격자', 'RepConTUR CT만, 원 CT 격자로 변환 (12-22 수정)', $ensR.R1)
    $segDefs += , @('R1+pp', 'R1 원격자 + 후처리', $ensR.R1_pp)
    $segDefs += , @('ENS R1∪T2L+pp', '사전 지정 주 앙상블: R1과 T2L 합집합 + 후처리', $ensR.ENS_R1uT2L_pp)
    $segDefs += , @('ENS R1∪T3L+pp', 'R1과 T3L 합집합 + 후처리 (참고)', $ensR.ENS_R1uT3L_pp)
    $segDefs += , @('ENS R1∩T3L+pp', 'R1과 T3L 교집합 + 후처리 (참고)', $ensR.ENS_R1nT3L_pp)
}
if ($ens4 -and $ens4.T4L) {
    $segDefs += , @('T4L', 'AtlasNet 미세조정 간+췌장, lr 1e-3, 500 ep', $ens4.T4L)
    $segDefs += , @('T4L+pp', 'T4L + 후처리', $ens4.T4L_pp)
    if ($r1ok) { $segDefs += , @('ENS R1∪T4L+pp', 'R1과 T4L 합집합 + 후처리 (참고)', $ens4.ENS_R1uT4L_pp) }
}
$r = @(); foreach ($s in $segDefs) { $v = $s[2]; if ($v) { $r += , @($s[0], $s[1], (F $v.dice_mean_pos), (F $v.dice_median_pos), (F $v.pooled_dice_pos), (F $v.sens), (F $v.spec)) } }
$nPos = $ens.T3L.n_pos; $nNeg = $ens.T3L.n_neg
T 'seg_liver' "간 종양 분할 (테스트 $($nPos + $nNeg) 스캔: 병변 0.5 mL 초과 $nPos, 그 외 $nNeg)" `
    ('Dice 평균/중앙값/합산은 병변 0.5 mL 초과 스캔만. 합산 Dice = 양성 스캔의 복셀을 모두 합쳐 한 번에 계산(큰 병변 비중이 큼). 민감도 = 양성 스캔에서 0.5 mL 초과 예측 비율, 특이도 = 음성 스캔에서 0.5 mL 이하 예측 비율. ' +
     '후처리(pp)는 사전에 정한 규칙(0.5 mL 이상, 3복셀 팽창 간 마스크 안 50% 이상 성분만 유지). ' + $(if ($r1ok) { 'R1 원격자 행은 12-22 축 순서 버그 수정 후 다시 만든 마스크. ENS 행 중 R1∪T2L+pp만 사전 지정, 나머지는 참고.' } else { 'R1 앙상블(ENS_*)은 R1 원 격자 변환 버그(R1 Dice 0.02)로 무효라 표에서 뺐음 (수정 후 재실행 중).' })) `
    @('모델', '설명', 'Dice 평균', 'Dice 중앙값', '합산 Dice', '민감도', '특이도') $r @((Best $r 2), (Best $r 4))

# ---------------------------------------------------------------- 2. pancreatic lesion segmentation
$r = @()
foreach ($s in @(@('T1', 'AtlasNet-Tumors 그대로', $pp.'T1/pancreas/none'), @('T1+pp', 'T1 + 후처리', $pp.'T1/pancreas/organ+min0.5'),
        @('T4', '간+췌장 미세조정, 100 ep', $pp.'T4/pancreas/none'), @('T4+pp', 'T4 + 후처리', $pp.'T4/pancreas/organ+min0.5'),
        @('R1', 'RepConTUR CT만 (1 mm)', (RepStats 'RES' 'pancreatic tumor')), @('R2', 'RepConTUR CT+판독문 (1 mm)', (RepStats 'GSEG' 'pancreatic tumor')))) {
    $v = $s[2]; if ($v) { $r += , @($s[0], $s[1], (F $v.dice_mean_pos), (F $v.dice_median_pos), (F $v.sens), (F $v.spec), "$($v.n_pos)") }
}
$panExtra = @()
if ($r1ok) { $panExtra += , @('R1 원격자', 'RepConTUR CT만, 원 CT 격자', $ensR.'pancreas/R1'); $panExtra += , @('R1+pp', 'R1 원격자 + 후처리', $ensR.'pancreas/R1_pp') }
if ($ens4) {
    $panExtra += , @('T4L', '간+췌장 미세조정, lr 1e-3, 500 ep', $ens4.'pancreas/T4L'); $panExtra += , @('T4L+pp', 'T4L + 후처리', $ens4.'pancreas/T4L_pp')
    if ($r1ok) { $panExtra += , @('ENS R1∪T4L+pp', 'R1과 T4L 합집합 + 후처리 (참고)', $ens4.'pancreas/ENS_R1uT4L_pp') }
}
foreach ($s in $panExtra) { $v = $s[2]; if ($v) { $r += , @($s[0], $s[1], (F $v.dice_mean_pos), (F $v.dice_median_pos), (F $v.sens), (F $v.spec), "$($v.n_pos)") } }
T 'seg_pancreas' '췌장 종양 분할 (C25 테스트 112 스캔)' $(if ($ens4 -and $ens4.'pancreas/T4L') { '같은 정의. 후처리는 췌장 마스크 기준 같은 규칙.' } else { '같은 정의. 췌장은 100 ep 학습(T4)만 있음 (T4L 500 ep 학습 중).' }) `
    @('모델', '설명', 'Dice 평균', 'Dice 중앙값', '민감도', '특이도', '양성 n') $r @((Best $r 2))

# ---------------------------------------------------------------- 3. stage 3: registration and RECIST
if ($st3e) {
    $r = @()
    $r += , @('대상 쌍', "$($st3e.pairs) (전체)", "$($st3a.pairs) (테스트)")
    $r += , @('정합: 간 SyN / affine / 실패', "$($st3e.registration_methods.'liver/syn') / $($st3e.registration_methods.'liver/affine') / $($st3e.registration_methods.'liver/failed')", "$($st3a.registration_methods.'liver/syn') / $($st3a.registration_methods.'liver/affine') / 0")
    $r += , @('간 장기 Dice 중앙값 affine -> SyN', ((F $st3e.organ_dice_affine_median_by_organ.liver) + ' -> ' + (F $st3e.organ_dice_syn_median_by_organ.liver)), ((F $st3a.organ_dice_affine_median_by_organ.liver) + ' -> ' + (F $st3a.organ_dice_syn_median_by_organ.liver)))
    $r += , @('췌장 장기 Dice (affine)', (F $st3e.organ_dice_final_median_by_organ.pancreas), '-')
    foreach ($k in 'PD', 'SD', 'PR', 'CR', 'NE') { $r += , @("간 RECIST $k", "$($st3e.liv_response_counts.$k)", "$($st3a.liv_response_counts.$k)") }
    $r += , @('판독문 라벨과 일치율 (PD 일치율)', ((F $st3e.liv_agreement_with_report) + ' (' + (F $st3e.liv_pd_agreement_with_report) + "), n=$($st3e.liv_n_compared)"), ((F $st3a.liv_agreement_with_report) + ' (' + (F $st3a.liv_pd_agreement_with_report) + "), n=$($st3a.liv_n_compared)"))
    $rv = $fu.recist_validation
    $r += , @('판독문 키워드 vs LLM 일치율', ((F $rv.keyword_vs_llm.agreement) + " (n=$($rv.keyword_vs_llm.n))"), '-')
    $r += , @('치료 여부 키워드 vs LLM 일치율', ((F $rv.treatment_keyword_vs_llm.agreement) + " (n=$($rv.treatment_keyword_vs_llm.n))"), '-')
    T 'stage3' '3단계: 환자 내 정합과 자동 RECIST (간)' '전문가 마스크는 전체 398명, T3L+pp 마스크는 테스트 79명. 정합은 간 기준 affine 후 종양 제외 SyN, 췌장은 affine만.' `
        @('항목', '전문가 마스크', 'T3L+pp 자동 마스크') $r @()
}

# ---------------------------------------------------------------- 4. next-visit PD prediction
$fsDesc = [ordered]@{ 'G1' = '병변 정량 (개수, 부피, 장경, 이전 변화율, 간격)'; 'G1+G2' = '+ 최대 병변 HU, GLCM 질감'; 'G1+G2+G3' = '+ 임상 (나이, 성별, 조영 시기, ICD, 치료 이력)'
    'G1+G2+G3+G4' = '+ 판독문 키워드'; 'G1+G2+G3+G4llm' = '+ 판독문 LLM 추출 (Nova Pro)'; 'G1+G2+G3+G4emb' = '+ 판독문 임베딩 (Titan v2, PCA)' }
foreach ($t in @(@('liv_clf', '간', 'pred_liver'), @('pan_clf', '췌장', 'pred_pancreas'))) {
    $m = $fu.($t[0]); if (-not $m) { continue }
    $r = @(); $best = $null; $bestV = -1
    foreach ($k in $fsDesc.Keys) {
        $va = $m."$k/lgb"; $vb = $m."$k/logreg"; if (-not $va -and -not $vb) { continue }
        $r += , @($k, $fsDesc[$k], ((F $va.auroc) + (CI $va.auroc_ci)), (F $va.auprc), ((F $vb.auroc) + (CI $vb.auroc_ci)), (F $vb.auprc))
        foreach ($v in $va, $vb) { if ($v -and $v.auroc -gt $bestV) { $bestV = $v.auroc; $best = $k } }
    }
    $note = "테스트 환자 기준, 괄호는 환자 단위 부트스트랩 95% 신뢰구간. 모델 선택은 학습 환자 5겹 그룹 교차검증."
    if ($t[0] -eq 'pan_clf') { $note += ' 췌장은 테스트 쌍이 적어 신뢰구간이 넓음.' }
    T $t[2] "다음 방문 PD 예측: $($t[1]) (전문가 마스크 기반 피처)" $note @('피처', '구성', 'LightGBM AUROC', 'AUPRC', '로지스틱 AUROC', 'AUPRC') $r @($best)
}
$r = @()
foreach ($t in @(@('liv_reg', '간'), @('pan_reg', '췌장'))) {
    $m = $fu.($t[0]); if (-not $m) { continue }
    foreach ($k in $fsDesc.Keys) { $va = $m."$k/lgb"; if ($va) { $r += , @($t[1], $k, ((F $va.corr) + (CI $va.corr_ci)), (F $va.mae 2)) } }
}
T 'pred_reg' '다음 방문 병변 부피 변화 회귀 (LightGBM)' '목표값은 log 부피 비. corr = 피어슨 상관.' @('대상', '피처', '상관 [95% CI]', 'MAE') $r @()

# ---------------------------------------------------------------- 5. comparison experiments 2-5
$r = @()
foreach ($k in 'C22_only', 'C22+C25') { $v = $fu.exp2_data_scope.$k; if ($v) { $r += , @($k, "$($v.n_train)", "$($v.n_test)", ((F $v.test.auroc) + (CI $v.test.auroc_ci)), (F $v.test.auprc), ((F $v.cv.auroc[0]) + ' +/- ' + (F $v.cv.auroc[1]))) } }
T 'exp2' '실험 2: 학습 데이터 범위 (간 PD, C22 테스트 쌍)' 'C25 환자의 간 병변 쌍을 학습에 추가해도 같은 테스트셋에서 차이 없음.' @('학습 데이터', '학습 쌍', '테스트 쌍', 'AUROC [95% CI]', 'AUPRC', 'CV AUROC') $r @()

$r = @()
foreach ($k in 'liver_only/lgb', 'liver_only/logreg', 'plus_pancreas/lgb', 'plus_pancreas/logreg') { $v = $fu.exp3_pancreas_info.$k; if ($v) { $r += , @($k, "$($v.n_features)", "$($v.n_test)", ((F $v.test.auroc) + (CI $v.test.auroc_ci)), ((F $v.cv.auroc[0]) + ' +/- ' + (F $v.cv.auroc[1]))) } }
T 'exp3' '실험 3: 췌장 정보 추가 (간 PD, 간과 췌장 병변이 모두 있는 C25 쌍)' "테스트 $($fu.exp3_pancreas_info.n_test)쌍 ($($fu.exp3_pancreas_info.'liver_only/lgb'.n_test_patients)명)뿐이라 결론 불가." @('피처', '피처 수', '테스트 쌍', 'AUROC [95% CI]', 'CV AUROC') $r @()

$r = @()
foreach ($o in @(@('exp4_treatment_liv', '간'), @('exp4_treatment_pan', '췌장'))) {
    $e = $fu.($o[0]); if (-not $e) { continue }
    foreach ($k in 'include', 'exclude', 'flag_feature') { $v = $e.$k; if ($v) { $r += , @($o[1], $k, "$($v.n_train)", "$($v.n_test)", ((F $v.test.auroc) + (CI $v.test.auroc_ci))) } }
}
T 'exp4' '실험 4: 치료 중인 쌍 처리 방식' ("include = 모두 사용, exclude = 판독문상 치료 중 쌍 제외, flag_feature = 치료 여부를 피처로 추가. 간 쌍의 치료 비율 " + (F $fu.exp4_treatment_liv.treated_fraction 2) + '.') `
    @('대상', '방식', '학습 쌍', '테스트 쌍', 'AUROC [95% CI]') $r @()

$r = @()
$e5 = $v2.exp5_auto_masks
if ($e5) { $r += , @('전문가 마스크', (F $e5.expert_masks.auroc), (F $e5.expert_masks.auprc), (F $e5.expert_masks.brier), '1.000 (기준)') }
if ($e5) { $r += , @('T2 자동 마스크 (후처리 없음)', ((F $e5.auto_masks.auroc) + (CI $e5.auto_masks.auroc_ci)), (F $e5.auto_masks.auprc), (F $e5.auto_masks.brier), (F $e5.recist_agreement)) }
if ($exp5R1) { $r += , @('R1+pp 자동 마스크 (RepConTUR, 수정 후)', ((F $exp5R1.auto_masks.auroc) + (CI $exp5R1.auto_masks.auroc_ci)), (F $exp5R1.auto_masks.auprc), (F $exp5R1.auto_masks.brier), (F $exp5R1.recist_agreement)) }
if ($exp5T3L) { $r += , @('T3L+pp 자동 마스크', ((F $exp5T3L.auto_masks.auroc) + (CI $exp5T3L.auto_masks.auroc_ci)), (F $exp5T3L.auto_masks.auprc), (F $exp5T3L.auto_masks.brier), (F $exp5T3L.recist_agreement)) }
T 'exp5' "실험 5: 자동 분할 마스크로 끝까지 돌린 PD 예측 (간, 테스트 $($e5.n_pairs_joined)쌍)" `
    '같은 모델(전문가 마스크 피처로 학습)에 자동 마스크로 다시 계산한 피처를 넣음. RECIST 일치율 = 자동 마스크 RECIST가 전문가 마스크 RECIST와 같은 비율.' `
    @('마스크', 'AUROC [95% CI]', 'AUPRC', 'Brier', 'RECIST 일치율') $r @('T3L+pp 자동 마스크')

# ---------------------------------------------------------------- 6. label quality
$r = @()
$lqDesc = [ordered]@{ 'base' = '전체 쌍, 영상 RECIST 라벨'; 'kw_agree' = '키워드 판독 라벨과 일치하는 쌍만'; 'llm_agree' = 'LLM 판독 라벨과 일치하는 쌍만'; 'llm_label' = 'LLM 판독 라벨을 정답으로'; 'clean_train' = '학습만 일치 쌍, 테스트는 전체' }
foreach ($k in $lqDesc.Keys) {
    foreach ($fs in 'G1+G2+G3', 'G1+G2+G3+G4emb') { $v = $lq.liv."$k/$fs"; if ($v) { $r += , @($k, $lqDesc[$k], $fs, "$($v.n_train)", "$($v.n_test)", ((F $v.auroc) + (CI $v.auroc_ci))) } }
}
T 'label_quality' '라벨 품질 실험 (간 PD)' '영상 RECIST와 판독문 라벨 일치율이 0.51이라 라벨 잡음을 걸러본 실험. 테스트셋이 행마다 달라 직접 비교는 주의.' `
    @('설정', '내용', '피처', '학습 쌍', '테스트 쌍', 'AUROC [95% CI]') $r @()

# ---------------------------------------------------------------- 7. future mask
$r = @()
$fr = $v2.future_mask_liv
if ($fr) {
    $r += , @('규칙: 변화 없음 (현재 마스크 그대로)', (F $fr.dice_nochange[0]), '-', "$($fr.n)")
    $r += , @('규칙: 예측 부피로 크기 조정', (F $fr.dice_pred_scaled[0]), '-', "$($fr.n)")
    $r += , @('규칙: 실제 부피로 크기 조정 (상한, oracle)', (F $fr.dice_oracle_scaled[0]), '-', "$($fr.n)")
}
foreach ($k in 'V1', 'V2', 'V3') {
    $v = $fm.$k; if (-not $v) { continue }
    $desc = @{ V1 = '3D U-Net V1: 마스크+간'; V2 = '3D U-Net V2: +CT'; V3 = '3D U-Net V3: +CT+간격' }[$k]
    $r += , @($desc, ((F $v.model_median) + ' (변화 없음 ' + (F $v.nochange_median) + ')'), $(if ($v.wilcoxon_p -lt 0.001) { 'p<0.001 (모델이 더 나쁨)' } else { 'p=' + (F $v.wilcoxon_p) }), "$($v.n_pairs)")
}
T 'future_mask' '다음 방문 병변 마스크 예측 (간, 테스트, Dice 중앙값)' 'U-Net은 방문 t 공간에서 t+1 마스크(역정합)를 예측. V1, V2는 학습 붕괴(검증 Dice 0). V3도 "변화 없음"과 차이 없음 (Wilcoxon).' `
    @('방법', 'Dice 중앙값', '검정', '쌍 수') $r @()

# ---------------------------------------------------------------- 8. paired statistics (jobs/stats, tools/fetch_rerun.ps1)
$stats = JQ 'stats\stats.json'
function PV($p) { if ($null -eq $p) { '-' } elseif ($p -lt 0.001) { '<0.001' } else { F $p } }
if ($stats) {
    $names = @{ T2L_pp = 'T2L+pp'; T3L_pp = 'T3L+pp'; T4_pp = 'T4+pp'; T4L_pp = 'T4L+pp'; R1_pp = 'R1+pp'; ENS_R1uT2L_pp = 'ENS R1∪T2L+pp'
        ENS_R1uT3L_pp = 'ENS R1∪T3L+pp'; ENS_R1uT4L_pp = 'ENS R1∪T4L+pp' }
    $nm = { param($x) if ($names.ContainsKey($x)) { $names[$x] } else { $x } }
    $qk = @{ 'pretraining at 500 epochs' = '사전학습 효과 (500 ep)'; 'pretraining at 100 epochs' = '사전학습 효과 (100 ep)'
        'longer training, from scratch' = '긴 학습 효과 (처음부터)'; 'longer training + lr 1e-3, fine-tune' = '긴 학습 + lr 1e-3 (미세조정)'
        'adding pancreas labels, 100 epochs (exp 1)' = '췌장 라벨 추가 (실험 1, 100 ep)'; 'adding pancreas labels, 500 epochs (exp 1)' = '췌장 라벨 추가 (실험 1, 500 ep)'
        'post-processing' = '후처리 효과'; 'pre-specified ensemble vs its own base' = '사전 지정 앙상블 효과'; 'ensemble with the best model (context)' = '최고 모델과 앙상블 (참고)'
        'zero-shot RepConTUR vs fine-tuned nnU-Net' = '제로샷 RepConTUR vs 미세조정 nnU-Net'; '500 vs 100 epochs' = '500 vs 100 ep'
        '500 vs 100 epochs, post-processed' = '500 vs 100 ep (후처리)'; 'same, post-processed' = '같은 비교 (후처리)'; 'ensemble vs RepConTUR' = '앙상블 vs RepConTUR' }
    $r = @()
    foreach ($p in $stats.seg_comparisons.PSObject.Properties) {
        $v = $p.Value; if ($v.skipped) { continue }
        $org = if ($v.organ -eq 'liver') { '간' } else { '췌장' }
        $spec = if ($null -ne $v.spec_a) { (F $v.spec_a) + ' -> ' + (F $v.spec_b) + ' (p ' + (PV $v.mcnemar_p) + ')' } else { '-' }
        $q = if ($qk.ContainsKey($v.question)) { $qk[$v.question] } else { $v.question }
        $r += , @($p.Name, $org, $q, ((& $nm $v.a) + ' -> ' + (& $nm $v.b)), "$($v.n_pos)", ((F $v.mean_a) + ' -> ' + (F $v.mean_b)),
            ((F $v.diff) + (CI $v.diff_ci)), (PV $v.wilcoxon_p_holm), ((F $v.pooled_diff) + (CI $v.pooled_diff_ci)), $spec)
    }
    T 'stats_seg' '통계 검정: 분할 (같은 스캔끼리 짝지은 비교, 병변 0.5 mL 초과 스캔)' `
        ('차이 = B - A의 스캔별 Dice 평균, 괄호는 환자 단위 부트스트랩 95% 신뢰구간(' + "$($stats.n_boot)" + '회). p = Wilcoxon 부호순위 검정, 장기별 Holm 보정. 특이도 p = McNemar 정확 검정. 비교 목록은 결과를 보기 전에 정함.') `
        @('ID', '장기', '질문', 'A -> B', '양성 n', 'Dice 평균 A -> B', '차이 [95% CI]', 'p (Holm)', '합산 Dice 차이 [95% CI]', '특이도 A -> B (p)') $r @()
    $r = @()
    $fsk = @{ 'G1' = '병변 정량'; 'G1+G2' = '+ 병변 HU, 질감'; 'G1+G2+G3' = '+ 임상'; 'G1+G2+G3+G4' = '+ 판독문 키워드'; 'G1+G2+G3+G4llm' = '+ 판독문 LLM'; 'G1+G2+G3+G4emb' = '+ 판독문 임베딩' }
    foreach ($p in $stats.prediction.comparisons.PSObject.Properties) {
        $v = $p.Value
        $r += , @($p.Name, $(if ($v.organ -eq 'liv') { '간 PD' } else { '췌장 PD' }), ($fsk[$v.a] + ' -> ' + $fsk[$v.b]), "$($v.n)",
            ((F $v.auroc_a) + ' -> ' + (F $v.auroc_b)), ((F $v.diff) + (CI $v.diff_ci)), ((PV $v.p_boot) + ' (' + (PV $v.p_boot_holm) + ')'))
    }
    $mk = @{ expert = '전문가 마스크'; T2 = 'T2 자동'; T3L = 'T3L+pp 자동'; R1 = 'R1+pp 자동' }
    foreach ($p in $stats.prediction.exp5.PSObject.Properties) {
        $v = $p.Value
        $r += , @('E5', '간 PD (실험 5)', ($mk["$($v.a)"] + ' -> ' + $mk["$($v.b)"]), "$($v.n)", ((F $v.auroc_a) + ' -> ' + (F $v.auroc_b)), ((F $v.diff) + (CI $v.diff_ci)), (PV $v.p_boot))
    }
    T 'stats_pred' '통계 검정: 예측 AUROC (같은 테스트 쌍끼리 짝지은 비교, LightGBM)' `
        'AUROC 차이 = B - A, 괄호는 환자 단위 부트스트랩 95% 신뢰구간. p = 부트스트랩 양측 p, 괄호 안은 M1~M6 Holm 보정. 실험 5는 같은 모델(G1+G2+G3+G4)에 전문가 / 자동 마스크 피처를 넣은 비교.' `
        @('ID', '대상', 'A -> B', '쌍 수', 'AUROC A -> B', '차이 [95% CI]', 'p (Holm)') $r @()
}

# ---------------------------------------------------------------- 9. false-positive cause analysis (jobs/fpcheck)
$fpc = JQ 'fpcheck\fp_summary.json'
if ($fpc) {
    $catName = [ordered]@{ A_label_missing_likely = 'A 정답 누락 가능 (판독문 간 병변 언급, LI-RADS 3 이상, 또는 AtlasNet 일치 + 다른 방문 병변)'
        B_treated_site = 'B 치료 부위 (치료 단어, HU 상위 10% > 300)'; C_benign_lookalike = 'C 양성 병변 유사 (낭종·혈관종, HU < 20)'
        D_outside_liver = 'D 간 밖'; E_unexplained = 'E 설명 불가' }
    $r = @()
    foreach ($k in $catName.Keys) { $r += , @($catName[$k], "$([int]$fpc.categories.$k)", "$([int]$fpc.categories_fp_ge_5ml.$k)") }
    $r += , @('합계 (병변 없는 스캔 중 오탐 있음)', "$($fpc.n_negative_with_fp) / $($fpc.n_negative)", "$($fpc.fp_volume_ml_negatives.'>=5 mL')")
    $c = $fpc.fp_vs_no_fp_negatives
    $r2 = @()
    $cmpNames = [ordered]@{ rep_liver_lesion = '판독문 간 병변 언급'; rep_treatment_kw = '판독문 치료 단어'; rep_post_treatment = '판독문 치료 후 변화'
            other_visit_lesion = '다른 방문에 전문가 병변 있음'; rep_benign = '판독문 낭종·혈관종'; llm_any_treatment = 'LLM 치료 언급' }
    foreach ($k in $cmpNames.GetEnumerator()) {
        $v = $c.($k.Key); if ($v) { $r2 += , @($k.Value, (F $v.with_fp.rate), (F $v.without_fp.rate)) }
    }
    T 'fp_check' "오탐 원인 분석: T3L+pp, 병변 없는 테스트 스캔 $($fpc.n_negative)개" `
        ("분류 규칙은 실행 전에 고정, 위에서부터 먼저 맞는 것. A는 넓은 규칙이라 치료한 병변도 포함될 수 있어 영상 확인 전에는 '정답 누락 확정'이 아님. 관찰 특이도 " + (F $fpc.specificity_observed) + ', A를 오탐에서 뺀 특이도(상한) ' + (F $fpc.specificity_excluding_A) + '. 오탐 덩어리 중 AtlasNet 원본도 병변으로 본 비율: 병변 없는 스캔 ' + (F $fpc.components_negative_scans.atlas_agrees_frac) + ', 병변 있는 스캔의 추가 덩어리 ' + (F $fpc.components_positive_scans_extra.atlas_agrees_frac) + '.') `
        @('분류', '스캔 수', '오탐 5 mL 이상') $r @()
    T 'fp_compare' '오탐이 있는 음성 스캔 vs 없는 음성 스캔' '같은 스캔 판독문(부정 문장 제외)과 같은 환자의 다른 방문 기준 비율. 판독문 원문은 저장하지 않음.' `
        @('특징', '오탐 있음', '오탐 없음') $r2 @()
}

# ---------------------------------------------------------------- outputs
$figDir = Join-Path $webData 'figures'; New-Item -ItemType Directory -Force $figDir | Out-Null
$docFig = Join-Path $root 'docs\figures'; New-Item -ItemType Directory -Force $docFig | Out-Null
$figs = @()
$figSrc = @('seg_liver_dice.png', 'seg_pancreas_dice.png', 'pred_liver_auroc.png', 'pred_pancreas_auroc.png', 'exp5_auroc.png' | ForEach-Object { Join-Path $B "stats\figures\$_" }) +
    @('shap_liv_clf.png', 'shap_pan_clf.png' | ForEach-Object { Join-Path $B "followup_T3L\figures\$_" })
foreach ($src in $figSrc) {   # aggregate charts only (no patient images), safe to keep in docs/
    if (Test-Path $src) { Copy-Item $src $figDir -Force; Copy-Item $src $docFig -Force; $figs += "figures/$(Split-Path $src -Leaf)" }
}
$res = [ordered]@{
    generated = (Get-Date -Format 'yyyy-MM-dd HH:mm'); tables = $tables; figures = $figs
    shap_liver = $fu.shap_liv_clf; shap_pancreas = $fu.shap_pan_clf
}
$utf8 = New-Object Text.UTF8Encoding $false
[IO.File]::WriteAllText((Join-Path $webData 'results.json'), ($res | ConvertTo-Json -Depth 10), $utf8)

$md = New-Object System.Text.StringBuilder
[void]$md.AppendLine("<!-- generated by tools/build_results.ps1 at $($res.generated). Do not edit by hand. -->")
foreach ($t in $tables) {
    [void]$md.AppendLine(''); [void]$md.AppendLine("### $($t.title)"); [void]$md.AppendLine('')
    [void]$md.AppendLine('| ' + ($t.columns -join ' | ') + ' |'); [void]$md.AppendLine('|' + (($t.columns | ForEach-Object { '---' }) -join '|') + '|')
    foreach ($row in $t.rows) {
        $cells = @($row | ForEach-Object { ($_ -replace '\|', '/') })
        if ($t.highlight -contains $cells[0]) { $cells = @($cells | ForEach-Object { "**$_**" }) }
        [void]$md.AppendLine('| ' + ($cells -join ' | ') + ' |')
    }
    if ($t.note) { [void]$md.AppendLine(''); [void]$md.AppendLine("주: $($t.note)") }
}
[IO.File]::WriteAllText((Join-Path $root 'docs\results_tables.md'), $md.ToString(), $utf8)
"wrote web/data/results.json ($($tables.Count) tables) and docs/results_tables.md"
