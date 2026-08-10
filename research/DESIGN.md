# DESIGN.md — Cross-Embodiment GPC 설계 문서

> 이 문서는 **왜 이렇게 설계했는가**를 기록한다.
> 코드 실행법은 `README.md`, 진행 상황·할 일은 `ROADMAP.md` 참고.

---

## 1. 한 줄 요약

DOF가 서로 다른 매니퓰레이터 여러 종(Franka 7 · UR5 6 · Lite6 6)을 **하나의 GNN 정책**으로
제어하고, 학습에 없던 팔로의 **전이(transfer)**를 보이는 것이 목표.
베이스는 GPC(Generative Predictive Control)이고, cross-embodiment 능력을 얹는다.

---

## 2. 목표 (Scope)

- **주 목표**: cross-embodiment 정책 전이. "2종으로 학습 → 미학습 1종에서 동작"을 정량적으로 보임.
- **task**: 랜덤 목표 좌표에 EE가 도달하는 reaching. 일정 시간마다 새 목표가 생성됨.
- **비목표(당분간)**: 마찰·접촉 정밀 모델링, 휴머노이드, 실로봇. 로드맵 후반으로 미룸.

---

## 3. 베이스 코드에서 물려받는 것 (CE_GPC = GPC fork)

원본: Kurtz & Burdick, *Generative Predictive Control* (arXiv:2502.13406).

- **프레임워크**: JAX + MuJoCo MJX (GPU 가속). **PyTorch 아님.**
- **SPC**: [Hydrax](https://github.com/vincekurtz/hydrax) 기반 sampling-based predictive control.
- **정책**: flow-matching policy.
- **GPC 루프**: (1) SPC로 데이터 생성 → (2) 생성모델 학습 → (3) 학습된 모델로 샘플링 분포 개선, 을 반복.
- **확장 지점** (원본 README 기준):
  - `Hydrax task`: cost function + system dynamics 정의
  - `gpc.envs.base.TrainingEnv`: `reset`, `get_obs`, `observation_size` 구현
  - 학습/테스트: `gpc.training.train`, `gpc.testing.test_interactive`

---

## 4. 핵심 설계 결정

### 4.1 cross-embodiment은 GNN 그래프가 담당한다
- 로봇을 **노드(관절) + 엣지(연결)** 그래프로 표현.
- DOF가 6이든 7이든 **노드 수만 달라지고 가중치는 공유** → 한 정책이 여러 팔 처리.
- MLP는 입력 크기 고정이라 불가, CNN은 순서만 알고 연결을 모름 → GNN이 정답.

### 4.2 OPFA는 "구조"가 아니라 "실험 프로토콜"만 참고한다
- OPFA의 인코더/디코더를 그대로 가져오지 **않는다**. GNN과 역할이 중복되기 때문:
  - OPFA의 "통일 디코더" = GNN의 **노드별 공유 readout**이 이미 제공.
  - OPFA의 "인코딩" = GNN의 **message passing**이 이미 제공.
- OPFA에서 실제로 빌려오는 것:
  - **전이 실험 프로토콜** (leave-one-out, 성공률·도달시간 지표)
  - (후순위) "기하 특징을 표현에 주입" 아이디어 → GNN **노드 특징**으로 흡수

### 4.3 동역학은 일단 시뮬 그대로 쓴다
- SPC는 rollout에 동역학 모델이 필요 → 당장은 **MuJoCo(MJX) 시뮬 동역학**을 그대로 사용.
- 학습된 GNN 동역학 모델(마찰·접촉 포함)은 **후순위 옵션**. 접촉 학습은 rollout 오차가 폭발하기 쉬워 reaching 성공 후에 도입.

### 4.4 기하 특징은 점군이 아니라 모델 파라미터에서 읽는다
- OPFA는 점군+3D conv로 형상을 "추정"했지만, 우리는 `mjmodel.xml`에 **정확한 기구학이 이미 있음**.
- 링크 길이·관절축·관절 한계·질량을 **파일에서 직접 읽어** 노드 특징으로 사용.
- → 3D conv 비용 회피. 5060 제약과 부합.

---

## 5. 아키텍처 개요

```
MuJoCo(MJX) 팔 3종  ──►  SPC(Hydrax)로 궤적 생성  ──►  GNN flow-matching 정책 학습
   (랜덤 reaching)        (시뮬 동역학 rollout,          (노드=관절, 특징=상태+기구학,
                          warm-start, 시연 불필요)         노드별 공유 readout=통일 디코더)
                                                                    │
                                                                    ▼
                                              실행 · leave-one-out 전이 평가
                                              (2종 학습 → 1종 미학습 전이)

cross-embodiment = GNN 그래프가 담당 / OPFA = 전이 실험 프로토콜만 참고
```

---

## 6. 이 코드베이스에 어떻게 얹히는가 (통합 지점)

가장 중요한 실무 섹션. 원본 확장 지점 위에 무엇을 바꿔야 하는지.

### 6.1 관측(observation)을 평평한 벡터 → 그래프로
- **문제**: 현재 `TrainingEnv.observation_size`는 `int` 하나 = 고정 크기 벡터.
  이 구조로는 DOF가 다른 팔을 한 정책에 넣을 수 없음 (정확히 MLP의 한계).
- **해결**: 관측을 **노드별 특징 집합 + 엣지(연결)**로 구성.
  - 노드 특징: `[관절각 θ, 각속도 θ̇, 관절축, 관절한계, 링크길이, (목표 관련)]`
  - 목표 좌표: EE 노드 또는 별도 goal 노드에 특징으로 주입.
  - 전역 정보(목표까지 거리 등): global node 또는 readout pooling.
- JAX에서는 그래프를 `jraph.GraphsTuple`로 표현하는 것이 자연스러움.

### 6.2 flow-matching velocity 네트워크를 GNN으로 교체
- GPC의 flow matching은 velocity(또는 score) 네트워크를 학습함.
- 그 네트워크를 **MLP → GNN(jraph/flax)**으로 교체.
- 출력은 **노드별 액션** (관절당 하나). 6DOF면 6개, 7DOF면 7개.

### 6.3 로봇마다 TrainingEnv / Hydrax task
- 팔 3종 각각에 대해 `TrainingEnv`와 Hydrax task(cost=목표까지 거리 등 + 시뮬 동역학) 정의.
- base→EE로 그래프 방향을 **정렬**해서 공유 가중치가 "몇 번째 관절"을 일관되게 보게 함.

### 6.4 JAX 유의사항 (중요)
- 이 레포는 JAX/MJX. **PyTorch Geometric 사용 불가.**
- GNN 라이브러리: `jraph`(경량, 함수형) 또는 `flax` 기반 직접 구현.
- 가변 노드 수를 배치할 때 JAX는 정적 shape를 선호 → 패딩/마스킹 또는 그래프 배칭(`jraph.batch`) 전략 필요.

---

## 7. SPC 안정화 메모 (현재 겪는 문제)

- **목표 주변 orbiting**: terminal cost + 목표 근처 속도 페널티 추가. 노이즈 annealing.
- **범위 벗어나면 발산**: 거리 비례 dense cost + 제어량 정규화 + 이전 해로 warm-start.
- warm-start는 GPC의 핵심 요소이자, 나중에 "학습된 정책이 SPC를 seeding"하는 선순환의 근거.

---

## 8. 열린 문제 / 리스크

- **매니퓰레이터는 일자 사슬**이라 단일 팔에선 GNN 이점이 약함 → 정당화는 오직 "가변 DOF 전이".
  반드시 **MLP(패딩) 베이스라인 대비 전이 우위**로 실험 증명할 것.
- **JAX 가변 그래프 배칭**이 구현상 까다로울 수 있음.
- **전이가 너무 쉽게 되어 보일 위험**: reaching은 IK+제어에 가까움. 필요 시 장애물/동적 목표로 난이도 상향.
- 학습된 동역학·형상 특징·GAT 등은 3090 24GB 확보 후 도입.

---

## 9. 결정 로그 (요약)

| 항목 | 결정 | 이유 |
|---|---|---|
| cross-embodiment 메커니즘 | GNN 그래프 | 가변 DOF·연결구조·일반화를 동시에 |
| OPFA 인코더/디코더 | 미사용 | GNN과 역할 중복 |
| OPFA 참고 범위 | 전이 실험 프로토콜 | 실험 설계 근거 |
| 동역학 | 시뮬(MJX) 우선 | 접촉 학습은 후순위 |
| 기하 특징 | 모델 파라미터 | 점군/3D conv 비용 회피 |
| GNN 종류 | 최단순(MPNN/GCN) 우선 | 먼저 "도는지" 확인 |
| 프레임워크 | JAX/MJX (기존 유지) | 베이스 코드가 JAX |
