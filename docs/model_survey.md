# 분할 모델 조사 (장기 분할, 종양 분할)

조사일: 2026-12-21. 각 모델 설명은 공식 페이지 내용을 요약했다.

## 1. 장기 분할 후보

| 모델 | 분할 대상 | 학습 데이터 | 라이선스 | 비고 |
|---|---|---|---|---|
| [AtlasNet-Organs](https://huggingface.co/AbdomenAtlas/AtlasNet) (BodyMaps) | 간 하위 구역, 췌장 하위 구역, 혈관(대동맥, IVC, SMA, CHA, CA, SA, 문맥, 비정맥), 장기 18종 | AbdomenAtlas 3.0 (CT 9,000건 이상) | CC BY-NC 4.0 | nnU-Net v2 체크포인트 (1.5 GB). CancerVerse와 같은 연구팀 |
| [OrganSubSegmenter](https://github.com/MrGiovanni/R-Super/blob/main/organ_masks/README.md) (R-Super) | 췌장 두부·몸통·꼬리, 신장 등 | AbdomenAtlas 2.0 | 확인 필요 | nnU-Net ResEnc L, 1 mm 등방성 |
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) `total` | 117개 구조물 (간, 췌장, 문맥·비정맥 포함) | TotalSegmentator 데이터셋 | Apache-2.0 | 설치가 쉽다 |
| TotalSegmentator `liver_segments` | Couinaud 8구역 | 작은 데이터셋 | 확인 필요 | README에 덜 견고하다고 적혀 있다 |
| [VISTA3D](https://github.com/Project-MONAI/VISTA/blob/main/vista3d/README.md) / NV-Segment-CTMR (NVIDIA) | 127개 구조물과 일부 병변 | 11,454건 | NVIDIA 비상업 라이선스 | NVIDIA는 대규모 자동 분할에 NV-Segment-CTMR을 권한다 |

## 2. 종양 분할 후보

| 방법 | 내용 | 장점 | 주의할 점 |
|---|---|---|---|
| nnU-Net 기본 (처음부터 학습) | 원래 계획의 M1, M2 | 검증된 기준선 | 학습 시간이 가장 길다 |
| nnU-Net ResEnc L (처음부터 학습) | nnU-Net의 더 큰 인코더 | 같은 프레임워크에서 보통 성능이 오른다 | GPU 메모리를 더 쓴다 |
| [AtlasNet-Tumors](https://huggingface.co/AbdomenAtlas/AtlasNet) 그대로 사용 | 간, 신장, 췌장 종양. AbdomenAtlas 3.0으로 학습한 nnU-Net (2.3 GB) | 학습 없이 바로 기준선을 얻는다 | 학습 데이터와 CancerVerse가 겹치는지 확인해야 한다 (3절) |
| AtlasNet-Tumors 미세조정 | 위 가중치에서 시작해 CancerVerse로 추가 학습 | 큰 데이터로 사전학습한 효과를 얻는다. 처음부터 학습하는 것보다 짧다 | AtlasNet 계획 파일(구조, 간격)에 맞춰야 한다 |
| [STU-Net](https://github.com/uni-medical/STU-Net) 미세조정 | TotalSegmentator로 사전학습한 nnU-Net 계열 | 간 전이 분할에서 사전학습 효과를 보인 [보고](https://arxiv.org/pdf/2604.07999)가 있다 | 확인 필요 |
| [LongiSeg / LongiTrack](https://github.com/MIC-DKFZ/LongiSeg) (DKFZ, MICCAI 2026) | 정합으로 기준 시점 병변 위치를 추적 시점에 옮기고, 기준 시점 병변 모양을 문맥으로 써서 추적 시점 병변을 분할한다 | 종단 추적 전용이다. autoPET IV 1위. [v1.1](https://huggingface.co/ykirchhoff/LongiTrack)은 PanTrack(췌장 종양과 간 전이)으로도 학습했다. 자동 모드가 있다 | 라이선스 확인 필요. 처음 보는 병변(새 병변)은 찾지 않는다 |
| [LesionLocator](https://github.com/MIC-DKFZ/LesionLocator) (DKFZ, CVPR 2025) | 점이나 상자 프롬프트로 병변을 분할하고 시점 간 추적한다 | 병변 종류와 상관없이 동작한다 | 프롬프트가 필요하다. 라이선스 확인 필요 |
| [RepConTUR](https://huggingface.co/Oncosoft-Research/RepConTUR) | CT와 판독문을 함께 넣는 멀티모달 종양 분할 | 판독문을 쓰는 사례로 참고할 만하다 | 자체 테스트에서 간 종양 Dice 0.52 수준이다. 합성 판독문으로 학습했다. CC BY-NC-SA 4.0 |

참고: 간암 데이터로 학습한 [합성곱, 상태공간, 트랜스포머 모델을 비교한 연구](https://www.mdpi.com/2072-6694/18/20/3362)에서는 외부 데이터에서 세 모델이 같은 증례에서 실패했다. 성능은 구조보다 병변 크기에 더 크게 좌우됐다. 그래서 구조를 여러 개 비교하기보다 학습 데이터 규모와 사전학습을 바꾸는 편이 효과가 클 것으로 본다.

## 3. 사전학습 모델의 데이터 겹침 위험 (2026-12-21 확인)

### 확인한 사실

| 항목 | 내용 | 출처 |
|---|---|---|
| CancerVerse 수집 기관 | 스위스와 튀르키예의 여러 기관 (2010~2025). 저자 소속에 University Hospital Basel, University of Zurich, Istanbul Medipol University가 있다 | [CancerVerse 논문](https://www.cs.jhu.edu/~zongwei/publication/li2026cancerverse.pdf) |
| CancerVerse 주석 방식 | 레지던트가 직접 그리고 전문의가 검토했다. MONAILabel은 도구로만 썼고 AI 사전 마스크나 의사 라벨은 쓰지 않았다고 명시한다 | 같은 논문 |
| AbdomenAtlas 3.0 구성 | CT 9,262건, 공개 데이터셋 17개, 기관 138곳. TotalSegmentator CT의 임상 기록을 쓴 보고서가 209건 있다. 즉 TotalSegmentator 데이터셋 스캔이 포함되어 있다 | [RadGPT 논문](https://arxiv.org/html/2501.04678) |
| TotalSegmentator 데이터셋 | University Hospital Basel 임상 CT 1,228건 | [TotalSegmentator 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/) |
| 팀 S3 메타데이터 | 스캔별 기관 정보가 없다. scanner, protocol 컬럼이 C22의 99%, C25의 95%에서 비어 있다 | 직접 집계 |

### 해석

- 겹칠 수 있는 경로가 있다: Basel 병원 → TotalSegmentator 데이터셋 → AbdomenAtlas 3.0 → AtlasNet, RepConTUR.
- 실제로 같은 스캔이 들어 있는지는 어느 논문에도 적혀 있지 않다. 확인되지 않았다.
- 튀르키예 쪽: Istanbul Medipol은 흉부 CT 데이터셋 CT-RATE의 출처다. RepConTUR의 CT 인코더가 CT-RATE로 사전학습되었으므로, 인코더 수준에서 약하게 겹칠 수 있다.
- CancerVerse 주석이 완전 수작업이므로, 주석 스타일 때문에 AtlasNet이 유리해지는 문제는 없다.
- 장기 모델(AtlasNet-Organs, TotalSegmentator)은 CancerVerse 장기 정답으로 평가하지 않으므로 겹침이 결과를 부풀리지 않는다.
- 장기 모델을 MSD나 AbdomenCT-1K 정답으로 평가할 때는 주의한다. AbdomenAtlas가 이 공개 데이터셋들을 포함했을 가능성이 있다.

### 대응

1. TotalSegmentator 데이터셋 CT와 우리 C22·C25 CT 2,179건을 비교하는 CPU 작업을 돌린다. 성별과 나이로 후보를 좁히고, 영상 지문(축 방향 HU 프로파일 상관)으로 같은 스캔인지 판정한다. 겹친 환자는 테스트 세트에서 빼서 학습 쪽으로 옮긴다.
2. 주 결과는 CancerVerse 학습 환자로만 학습한 모델(T2) 기준으로 둔다. AtlasNet 계열과 RepConTUR 결과는 "외부 사전학습 모델" 결과로 함께 보고하고 이 한계를 적는다.

### 덧붙여 찾은 것

- CancerVerse 논문은 CancerVerse로 학습한 분할 백본 5종을 공개했다고 적고 있다. 아직 위치를 찾지 못했다. 이 모델들은 CancerVerse로 학습했으므로, 쓰려면 논문의 공식 분할을 따라야 한다.

## 4. 제안

- 장기 분할: AtlasNet-Organs를 주 모델로 쓴다. 간과 췌장의 하위 구역과 문맥이 한 번에 나와서, 영역 분할과 혈관 침범 피처를 따로 만들 필요가 없다. TotalSegmentator를 비교 모델로 둔다.
- 종양 분할: 아래 4가지를 GPU 여러 대에서 동시에 돌려 비교한다.
  - T1: AtlasNet-Tumors를 그대로 쓴다
  - T2: nnU-Net을 처음부터 학습한다 (간만)
  - T3: AtlasNet-Tumors를 간만으로 미세조정한다
  - T4: AtlasNet-Tumors를 간과 췌장으로 미세조정한다
- 비교 실험 ①은 T3와 T4를 비교한다.
- 종단 추적: LongiTrack을 3a·3b단계(정합과 병변 매칭)의 비교 방법으로 넣는다. 우리가 만든 정합과 헝가리안 매칭 방식과 비교한다.
