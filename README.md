<p align="center">
  <img src="docs/images/hero.png" alt="간·췌장 종양 3D 추적과 진행 예측 (공개 데이터 HCC-TACE-Seg의 실제 CT)" width="100%">
</p>

<div align="center">

# 🔮 Onco Trace 3D 🔮

**종단 CT 기반 간·췌장 종양 3D 분할 · 추적 · 진행 예측 파이프라인**

![AIEX](https://img.shields.io/badge/SKKU%20%C3%97%20AWS-AIEX-9046FF?style=for-the-badge)
![Team](https://img.shields.io/badge/P3-Team%2003-6B35C9?style=for-the-badge)
![Kiro](https://img.shields.io/badge/built%20with-Kiro-9046FF?style=for-the-badge)

![SageMaker](https://img.shields.io/badge/Amazon%20SageMaker-2D1B55?style=flat-square)
![Bedrock](https://img.shields.io/badge/Amazon%20Bedrock-2D1B55?style=flat-square)
![nnU-Net](https://img.shields.io/badge/nnU--Net%20v2-2D1B55?style=flat-square)
![ANTs](https://img.shields.io/badge/ANTs%20registration-2D1B55?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM%20%2B%20SHAP-2D1B55?style=flat-square)
![NiiVue](https://img.shields.io/badge/NiiVue%203D-2D1B55?style=flat-square)

</div>

암 환자는 치료하는 동안 CT를 여러 번 찍고, 의료진은 그때마다 종양이 커졌는지 줄었는지 비교합니다.
**Onco Trace 3D는 그 비교 과정을 세 단계로 자동화합니다.**

1. **찾기**: CT에서 간·췌장 종양을 3D로 분할합니다.
2. **재기**: 같은 환자의 이전·다음 CT를 맞추고, 병변을 짝지어 RECIST 방식으로 변화를 판정합니다.
3. **내다보기**: 지금까지의 정보로 다음 방문에서 진행(PD)할지 예측합니다.

> 💜 교육·연구용 프로토타입이며 진단에 쓰지 않습니다.
> 이 페이지의 CT는 재배포가 허용된 공개 데이터 **[TCIA HCC-TACE-Seg](https://doi.org/10.7937/tcia.5fna-0924) (CC BY 4.0)** 에 학습한 모델을 돌린 결과입니다. 학습에 쓴 CancerVerse 영상과 모델 가중치는 저장소에 없습니다.

## 🎬 실제 CT로 보기

<p align="center">
  <img src="docs/images/demo.gif" alt="HCC_004 환자의 색전술 전과 후 3D 회전: 간, 췌장, 모델이 찾은 병변" width="80%">
</p>

간암 색전술(TACE) 전과 후의 CT입니다. 주황색이 모델이 찾은 병변이고, 보라색이 간과 췌장입니다.

![전문가 윤곽과 모델 분할 비교 (실제 CT)](docs/images/compare.png)

두 검사를 나란히 놓고 3면 영상과 3D를 함께 보는 [비교 뷰어](web/)입니다.

![3D 비교 뷰어에 공개 데이터를 넣은 화면](docs/images/viewer.png)

<sub>영상 출처와 라이선스, 가공 내용은 [docs/images/CREDITS.md](docs/images/CREDITS.md)에 있습니다. 뷰어의 부피와 Dice는 2.5 mm 재표본 근사값입니다.</sub>

## 🧭 목차

- [배경](#-배경)
- [주요 기능](#-주요-기능)
- [결과](#-결과)
- [파이프라인](#-파이프라인)
- [AWS 구성](#-aws-구성)
- [평가 원칙](#-평가-원칙)
- [폴더 구성](#-폴더-구성)
- [실행 방법](#-실행-방법)
- [한계](#-한계)
- [데이터와 도구](#-데이터와-도구)

## 📌 배경

종양이 진행했는지 판단하려면 방문마다 병변을 찾아 크기를 재고, 이전 검사의 같은 병변과 짝지어야 합니다.
병변이 여러 개이거나 새 병변이 생기면 비교는 더 번거로워집니다.

이 프로젝트는 [CancerVerse](#-데이터와-도구) 종단 복부 CT(환자 981명, 방문 쌍 1,161개)로 이 과정을 만들어 보고,
**어디까지 자동으로 해도 되는지**를 숫자로 확인했습니다.

## 🧩 주요 기능

| 기능 | 내용 |
|---|---|
| **3D 종양 분할** | AtlasNet-Tumors 사전학습 nnU-Net을 간+췌장 라벨로 미세조정(T4L), 작은 덩어리와 장기 밖 예측을 거르는 후처리 |
| **제로샷 비교** | RepConTUR를 CT만 / CT+판독문으로 실행해 미세조정 모델과 비교 |
| **방문 간 정합** | 간은 affine 후 종양을 제외한 SyN, 췌장은 affine |
| **병변 추적** | 병변 분리 → 헝가리안 매칭 → 표적 병변 장경 합 → RECIST(CR·PR·SD·PD) |
| **판독문 활용** | 키워드, LLM 추출(Nova Pro, Claude Sonnet 5.5), 임베딩(Titan v2) 세 방식 |
| **진행 예측** | 병변 크기·질감·임상·판독문 특징 → LightGBM, SHAP으로 근거 확인 |
| **3D 비교 뷰어** | 두 방문 나란히 보기, 마스크 켜고 끄기, 일치·놓침·과분할 표시, 외부 요청 없음 |

## 📈 결과

테스트 환자 196명 기준입니다. 전체 표와 정의는 [docs/results.md](docs/results.md), [docs/results_tables.md](docs/results_tables.md)에 있습니다.

### 종양 분할

![종양 분할 Dice 비교](docs/images/chart_seg.svg)

| 최종 모델 T4L | Dice 평균 | Dice 중앙값 | 민감도 | 특이도 |
|---|---:|---:|---:|---:|
| 간 (병변 스캔 260 / 음성 167) | **0.759** | 0.871 | 0.973 | 0.515 |
| 췌장 (병변 스캔 79) | **0.553** | 0.683 | 0.911 | 0.636 |

- **사전학습의 이득은 낮은 학습률로 길게 학습했을 때 나타났습니다.** 100 에포크(lr 1e-2)에서는 처음부터 학습한 모델이 나았고(-0.048), 500 에포크(미세조정 lr 1e-3)에서는 미세조정이 앞섰습니다(+0.097 [0.07, 0.12]).
- 간 성능은 간만 학습한 T3L(0.747)과 같은 수준입니다(+0.013 [-0.002, 0.029]).
- 간에서는 RepConTUR를 합친 앙상블이 미세조정 모델 단독보다 낮았습니다.

### 다음 방문 진행 예측

![다음 방문 진행 예측 AUROC](docs/images/chart_pred.svg)

- 간은 병변의 크기·질감만으로 0.69이고, **판독문 정보를 더해도 늘지 않았습니다**(-0.005 ~ +0.005).
- 췌장은 판독문 임베딩을 더하면 0.81이지만 테스트가 37쌍이라 신뢰구간이 넓고, 다중비교 보정 후에는 유의하지 않습니다(p=0.19).

### 자동화의 병목

![전문가 마스크와 자동 마스크의 예측 성능](docs/images/chart_exp5.svg)

전문가 마스크 대신 자동 마스크를 넣으면 AUROC가 0.681에서 0.573으로 떨어집니다(-0.108 [-0.19, -0.04], p=0.002).
지금 수준에서는 **분할 결과를 사람이 확인한 뒤** 예측에 쓰는 것이 맞습니다.

### 오탐은 정말 오탐일까

병변이 없다고 표시된 테스트 스캔 167개 중 62개에서 모델이 병변을 그렸습니다. 사전에 정한 규칙으로 나눠 보니 51개는 **정답 누락 가능성**이 있는 경우였습니다
(오탐이 난 스캔은 나지 않은 음성 스캔보다 같은 환자의 다른 방문에 병변이 있는 비율이 두 배였습니다: 0.66 vs 0.32). 영상으로 직접 확인하지 않았으므로 가능성 단계입니다.

### 공개 데이터에서는 어땠나

결과를 보기 전에 **환자 ID 순서대로 처음 15명**(HCC_001~015)을 정해 T4L을 그대로 돌렸습니다. 색전술 전 CT를 전문가 마스크와 비교했습니다.

![HCC-TACE-Seg 15명의 환자별 Dice](docs/images/chart_public.svg)

| 색전술 전 CT, 15명 | Dice 평균 | Dice 중앙값 |
|---|---:|---:|
| **T4L + 후처리** | **0.595** | **0.680** |
| AtlasNet-Tumors 그대로 (사전학습 모델) | 0.221 | 0.098 |

- 위 이미지의 HCC_004(0.91)와 HCC_007(0.93)은 **잘 나온 사례를 고른 것**입니다. 전체 분포는 차트를 보세요.
- 크게 실패한 사례도 있습니다. HCC_003(종양 1.8 L, 0.04), HCC_011(0.09), HCC_012(0.00).
- 색전술 후 CT에는 정답 라벨이 없어 평가하지 않았습니다. 3명(006, 010, 015)은 모델 병변이 0 mL인데, 실제로 사라진 것인지 놓친 것인지 알 수 없습니다.
- **외부 검증이 아니라 시연입니다.** 이 데이터가 사전학습 모델(AtlasNet)의 학습에 쓰였는지 확인하지 못했습니다.

## 🔬 파이프라인

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#EFE6FF','primaryBorderColor':'#9046FF','primaryTextColor':'#1B0B33','lineColor':'#9046FF','secondaryColor':'#F7F3FF','tertiaryColor':'#FBF9FF'}}}%%
flowchart LR
    CT["종단 복부 CT<br/>981명"] --> SPLIT["환자 단위 분할<br/>785 / 196"]
    SPLIT --> SEG["종양 분할<br/>nnU-Net T4L · RepConTUR"]
    SEG --> REG["방문 간 정합<br/>ANTs"]
    REG --> TRACK["병변 매칭<br/>RECIST"]
    REPORT["판독문"] --> FEAT
    TRACK --> FEAT["특징 추출<br/>크기 · 질감 · 임상"]
    FEAT --> PRED["LightGBM<br/>다음 방문 PD · 부피 변화"]
    PRED --> VIEW["3D 비교 뷰어<br/>NiiVue · SHAP"]
```

## 🟪 AWS 구성

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#EFE6FF','primaryBorderColor':'#9046FF','primaryTextColor':'#1B0B33','lineColor':'#9046FF','edgeLabelBackground':'#EFE6FF'}}}%%
flowchart LR
    PC["제출 스크립트<br/>PowerShell"] -->|"Training Job 생성"| SM["Amazon SageMaker<br/>ml.g6e · ml.g5 · ml.m5"]
    S3[("Amazon S3<br/>CT · 결과")] <--> SM
    SM <-->|"판독문 라벨 · 임베딩"| BR["Amazon Bedrock<br/>Nova Pro · Claude · Titan"]
```

학습, 추론, 분석 계산은 모두 SageMaker Training Job으로 돌렸습니다. 긴 작업은 앞 작업이 끝나기를 기다렸다가 이어서 실행하는 오케스트레이터 Job으로 무인 실행했습니다.

## 🧪 평가 원칙

- **환자 단위 분할**: 같은 환자의 CT가 학습과 테스트에 나뉘어 들어가지 않습니다(코호트·다회 방문 여부로 층화, 20%).
- **사전학습 데이터 중복 검사**: 3D 지문 비교에서 중복 0건(최고 유사도 0.899, 기준 0.95).
- **규칙 먼저, 결과 나중**: 후처리 규칙과 오탐 분류 규칙은 해당 결과를 보기 전에, 통계 비교 목록은 마지막 재실행 결과를 보기 전에 정했습니다.
- **짝지은 비교**: 같은 스캔·같은 방문 쌍끼리 비교하고, 환자 단위 부트스트랩 95% 신뢰구간과 Holm 보정 p값을 씁니다.
- **안 된 것도 기록**: 다음 방문 병변 모양을 예측하는 3D U-Net은 "변화 없음"을 넘지 못했습니다.

## 📁 폴더 구성

| 폴더 | 내용 |
|---|---|
| `jobs/` | SageMaker 작업 제출 스크립트(`submit_*.ps1`)와 진입 코드: `seg`, `repcontur`, `stage3`, `model`, `stats`, `fpcheck`, `reports`, `demo`, `publicdemo` 등 |
| `tools/` | 결과 내려받기·표 생성·점검 스크립트. `tools/readme/`는 이 페이지의 이미지와 차트, `tools/synthetic/`은 데이터 없이 뷰어를 열어 보는 합성 모형 |
| `web/` | NiiVue 3D 비교 뷰어 (데이터 `web/data/`는 없음) |
| `docs/` | 결과 표, 모델 조사, 이미지와 차트 |

## 💻 실행 방법

### 합성 모형으로 뷰어 열기 (데이터 없이 가능)

```bash
pip install numpy
python tools/synthetic/make_phantom.py build/synthetic
python -m http.server 8000 --bind 127.0.0.1 --directory build/synthetic/viewer
```

브라우저에서 `http://127.0.0.1:8000/?p=S01&pair=1&auto=t4l&clip=1`을 엽니다.

### 공개 데이터 결과 다시 만들기

학습한 T4L 가중치가 있어야 합니다(저장소에는 없음).

```powershell
.\jobs\submit_publicdemo.ps1 -Patients (1..15 | ForEach-Object { 'HCC_{0:d3}' -f $_ })   # SageMaker, ml.g5.xlarge
# 결과 폴더(02_results/liver/publicdemo/<job>/)를 내려받은 뒤
python tools/readme/render_public.py <결과 폴더>      # numpy, scipy, nibabel, pillow, playwright
python tools/readme/make_charts.py
```

### 실제 파이프라인

1. `jobs/common/submit_job.ps1`의 자리표시자 `<AWS_ACCOUNT_ID>`, `<SAGEMAKER_EXECUTION_ROLE_ARN>`, `<S3_BUCKET>`을 채웁니다.
2. `tools/make_split.ps1` → `jobs/submit_batch1.ps1 -Which overlap|train_eval|infer`
3. `jobs/submit_postproc.ps1` → `submit_repcontur.ps1` → `submit_reports.ps1`
4. `jobs/submit_stage3.ps1` → `submit_model.ps1` (`submit_pipeline.ps1`로 묶어서 실행 가능)
5. `jobs/submit_stats.ps1`, `submit_fpcheck.ps1`, `submit_demo.ps1` → `tools/fetch_*.ps1`, `tools/build_results.ps1`

데이터 사용 승인과 AWS 계정이 필요합니다.

## 🚧 한계

- 테스트 분할 하나로만 평가했고 **외부 기관 검증이 없습니다.** 공개 데이터 15명은 시연용입니다.
- 간 분할의 특이도(0.515, 후처리 시 0.635)가 낮아 병변이 없는 CT에서도 자주 그립니다.
- 췌장 분할(0.553)은 간보다 약하고, 췌장 예측은 표본이 작습니다.
- 영상 기반 RECIST와 판독문 라벨의 일치율은 간 0.509, 췌장 0.405입니다. 정답 자체에 잡음이 있습니다.
- 판독문 키워드 특징은 부정 표현("no new lesion")을 처리하지 않습니다.
- CT+판독문 분할(R2)은 같은 검사의 판독문을 쓰므로 연구 비교용입니다.

## 🔗 데이터와 도구

**데이터**
- **CancerVerse** 종단 복부 CT, CC BY-NC-ND 4.0 (학습·평가). 영상·마스크·환자 단위 자료는 저장소에 넣지 않았습니다.
- **HCC-TACE-Seg** (이 페이지의 CT 이미지), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Moawad, A. W. 외, The Cancer Imaging Archive, [doi:10.7937/tcia.5fna-0924](https://doi.org/10.7937/tcia.5fna-0924) · 논문 [doi:10.1038/s41597-023-01928-3](https://doi.org/10.1038/s41597-023-01928-3)

**모델과 라이브러리**
- AtlasNet-Tumors(사전학습 가중치), nnU-Net v2, RepConTUR, ANTs, LightGBM, SHAP
- Amazon Bedrock: Nova Pro, Claude Sonnet 5.5, Titan Text Embeddings v2
- [NiiVue](https://github.com/niivue/niivue) 0.69 (BSD-2, [라이선스](web/vendor/NIIVUE_LICENSE.txt))

**AI 도구 활용**
- 코드 작성, 오류 수정, 문서 정리에 AI 코딩 도구 **Kiro**를 사용했습니다.

**팀**
- 팀 프로젝트 중 영상 모니터링 파트의 코드와 결과입니다. 다른 파트(약물 간손상 검토)는 포함하지 않았습니다.
