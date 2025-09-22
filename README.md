# Repeat Buyers Prediction

### Tianchi (Alibaba Cloud) - Challenge the Baseline
2025. 5., Personal Project, https://tianchi.aliyun.com/competition/entrance/231576

- 장기 고객을 예측하여 프로모션 비용 및 매출 개선 목표
- 사전학습: user, merchant, item, brand 등 id embedding 학습 (GDCN)
    - dataset.ipynb: 결측치/중복 처리, 사전학습 label 설정 -> 사전학습 데이터셋
    - 0531_gdcn.ipynb: GDCN 구현 및 학습 (Colab)

- 최종분류: (user id, merchant id) → 장기 고객 여부
    - final_data.ipynb: user, merchant 와 관계된 제품, 브랜드 embedding feature 활용 / Class-balanced loss 도입
    - final_train.py: 최종 고객 분류 학습 및 추적, test 예측 생성