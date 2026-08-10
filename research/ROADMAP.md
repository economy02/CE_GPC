# ROADMAP.md — 진행 단계 & 할 일

> 설계 근거는 `Paper_idea_summary.md`, 기존 GNN 설계 배경은 `DESIGN.md`,
> 실험상 판단 근거는 `EXPERIMENT_LOG.md`, 빠른 baseline은 `CB_README.md` 참고.
> 원칙: **한 번에 하나씩.** 현재 1차 연구는 GNN universal joint policy가 아니라
> **Shared Task-Space Flow + Robot-Specific MPPI/SPC**로 좁힌다.
> 구현 원칙: 새 기능보다 먼저 **작은 평가/검증 harness**를 만든다.

---

## 현재 연구 방향 요약

기존 방향:

```text
robot graph observation -> shared GNN policy -> node-wise joint action
```

수정된 1차 연구 방향:

```text
robot-specific MPPI/SPC teacher
-> common task-space trajectory dataset
-> shared Flow Matching policy
-> robot-specific MPPI/SPC executor
```

핵심 판단:

- cross-embodiment에서 공유할 것은 robot-specific joint action이 아니라
  **task-space motion distribution**으로 둔다.
- 1차 공통 표현은 **current-EE-relative future EE position trajectory**로 둔다.
  `Y_k = p_EE,t+k - p_EE,t`.
- 실제 joint action 생성과 near-goal stabilization, joint limit, dynamics constraint는
  각 로봇의 MPPI/SPC가 담당한다.
- GNN policy, DOB, residual RL, sim-to-real은 1차 논문 이후 확장으로 둔다.

---

## 마일스톤 0 — 베이스 manipulator MPPI/SPC 안정화

학습 전에 teacher controller가 안정적으로 reaching을 수행하는지 확인한다.

- [x] Lite6, UR5e, Franka `TrainingEnv`와 Hydrax task 추가
- [x] manipulator reaching cost shaping 적용
- [x] controller warm-start 적용
- [x] `spc` command와 controller 선택 옵션 추가
- [x] PredictiveSampling과 MPPI 비교
- [x] MPPI를 기본 teacher/controller로 채택
- [x] teacher MPPI 평가 harness 작성
- [ ] 각 로봇별 MPPI reaching 성공률과 평균 도달 시간 정량 로그 저장

**완료 기준**: Lite6, UR5e, Franka에서 pure MPPI가 랜덤 목표에 안정적으로 도달하고,
실패 케이스가 기록되어 있다.

---

## 마일스톤 1 — 기존 joint-space GPC 한계 정리

새 방향으로 pivot하는 실험적 근거를 남긴다.

- [x] robot-specific MLP/CNN-GPC 학습 실행
- [x] policy cost, SPC cost, loss 감소 확인
- [x] viewer에서 policy-only near-goal drift/orbiting 확인
- [x] bootstrapped MPPI/PredictiveSampling에서 policy samples가 성능을 악화할 수 있음 확인
- [ ] 결과 표 정리: pure MPPI vs policy-only vs bootstrapped sampling
- [ ] 실패 영상 또는 trajectory plot 저장

**완료 기준**: “joint-space Flow policy를 직접 실행하는 구조는 near-goal 안정화가 약하다”는
pivot 근거를 실험 로그와 figure로 제시.

---

## 마일스톤 2 — Common Task-Space Dataset Harness

MPPI teacher가 생성한 robot-specific joint trajectory를 공통 task-space trajectory로 변환한다.

- [ ] 공통 표현 확정
  - [ ] primary: `Y_k = p_EE,t+k - p_EE,t`
  - [ ] ablation A: final-goal only
  - [ ] ablation B: step delta `p_EE,t+k+1 - p_EE,t+k`
- [ ] dataset schema 정의
  - [ ] observation: current EE position, EE velocity, target position, target error
  - [ ] target: future EE trajectory `Y[t:t+H]`
  - [ ] metadata: robot id, cost, success flag, initial state, goal
- [ ] `simulate_episode`와 별도로 teacher-only dataset collector 작성
- [ ] MPPI best action sequence rollout에서 EE trajectory 추출
- [ ] Lite6, UR5e, Franka 각각 동일 포맷으로 dataset 저장
- [ ] dataset sanity check
  - [ ] shape 확인
  - [ ] EE trajectory가 target 방향으로 이동하는지 plot
  - [ ] robot별 workspace 분포 확인

**완료 기준**: 세 로봇의 MPPI teacher rollout이 하나의 task-space dataset 포맷으로 저장되고,
Flow 학습에 바로 사용할 수 있다.

---

## 마일스톤 3 — Shared Task-Space Flow Matching Policy

기존 `Policy`가 joint action sequence를 생성하던 구조를 task-space trajectory 생성으로 분리한다.

- [ ] `TaskSpacePolicy` 또는 equivalent wrapper 추가
  - [ ] output bounds: EE position 또는 delta bounds
  - [ ] observation normalizer
  - [ ] Flow integration 로직 재사용
- [ ] `DenoisingMLP`/`DenoisingCNN`을 action dim 3 task-space target에 맞춰 사용
- [ ] task-space dataset에 대한 `fit_task_space_policy` 작성
- [ ] 단일 로봇 dataset으로 overfit test
- [ ] 세 로봇 mixed dataset으로 shared policy 학습
- [ ] generated EE trajectory 시각화

**완료 기준**: 하나의 Flow policy가 robot id 없이도 목표 방향의 plausible EE reference trajectory를 생성한다.

---

## 마일스톤 4 — Flow + IK 실행 baseline

SPC tracking 전에 가장 단순한 decoder baseline을 만든다.

- [x] Lite6 policy -> Franka direct/structured transfer prototype 작성
- [ ] shared task-space Flow output을 각 로봇 IK로 decode
- [ ] damped least-squares Jacobian IK 공통 유틸 정리
- [ ] direct joint transfer와 task-space IK 비교
- [ ] IK failure mode 기록
  - [ ] singularity
  - [ ] joint limit
  - [ ] overshoot
  - [ ] delta 누적 drift

**완료 기준**: task-space representation이 raw joint transfer보다 cross-embodiment에 유리한지
빠르게 확인한다.

---

## 마일스톤 5 — Flow Reference + Robot-Specific MPPI/SPC 실행

논문 핵심 실행 구조를 구현한다.

- [ ] reference-tracking MPPI/SPC task 설계
  - [ ] Flow가 생성한 `Y_ref[t:t+H]`를 cost에 주입
  - [ ] `J_ref = sum ||p_EE(x_k) - Y_ref[k]||^2`
  - [ ] 기존 goal, velocity, control, joint-limit cost와 결합
- [ ] runtime reference를 Hydrax task/controller에 전달하는 방식 확정
- [ ] Flow-only, Flow+IK, Flow+MPPI/SPC 실행 루프 작성
- [ ] near-goal stabilization 확인
- [ ] latency 측정

**완료 기준**: Flow가 만든 task-space reference를 각 로봇 MPPI/SPC가 추적하며,
policy-only보다 안정적으로 reaching한다.

---

## 마일스톤 6 — Leave-One-Out Cross-Embodiment 평가

1차 논문의 핵심 결과를 만든다.

- [ ] Lite6 + UR5e 학습 -> Franka 평가
- [ ] Lite6 + Franka 학습 -> UR5e 평가
- [ ] UR5e + Franka 학습 -> Lite6 평가
- [ ] 비교군
  - [ ] pure MPPI teacher
  - [ ] robot-specific joint-space GPC
  - [ ] direct joint transfer
  - [ ] task-space Flow + IK
  - [ ] task-space Flow + MPPI/SPC
- [ ] 지표
  - [ ] success rate
  - [ ] final EE error
  - [ ] time-to-reach
  - [ ] trajectory length/efficiency
  - [ ] control smoothness
  - [ ] joint limit violation
  - [ ] solve/inference latency

**완료 기준**: “shared task-space Flow + robot-specific MPPI/SPC가 cross-embodiment transfer에서
가장 안정적이다”는 결과를 표와 plot으로 제시.

---

## 마일스톤 7 — Cost-Weighted Flow Matching

SPC/MPPI cost를 Flow Matching 학습 가중치로 사용한다.

- [ ] dataset에 trajectory cost 저장
- [ ] `w_i = softmax(-J_i / lambda)` 방식 구현
- [ ] 일반 Flow Matching과 Cost-Weighted Flow Matching 비교
- [ ] 낮은 cost trajectory 중심으로 mode가 좋아지는지 확인
- [ ] lambda sensitivity 측정

**완료 기준**: Cost-Weighted Flow Matching이 일반 Flow Matching보다 성공률,
tracking error, sampling efficiency 중 하나 이상을 개선한다.

---

## 마일스톤 8 — 난이도 상향

기본 reaching 결과가 나온 뒤에만 진행한다.

- [ ] obstacle avoidance reaching
- [ ] moving target reaching
- [ ] multimodal trajectory 생성 확인
- [ ] Flow+IK와 Flow+MPPI/SPC 차이가 커지는 상황 구성

**완료 기준**: MPPI/SPC correction이 단순 IK보다 제약조건/OOD 상황에서 강건함을 보인다.

---

## 후속 확장 — 1차 논문 이후

현재는 범위를 넓히지 않는다. 아래는 1차 결과가 나온 뒤 선택적으로 진행한다.

- [ ] GNN graph policy 재도입
  - [ ] robot graph observation
  - [ ] node-wise joint action
  - [ ] task-space Flow와의 hybrid 구조 비교
- [ ] DOB 기반 외란 보상
- [ ] learned residual dynamics
- [ ] residual RL
- [ ] domain randomization
- [ ] real robot sim-to-real
- [ ] pick-and-place/contact manipulation
- [ ] GAT / Graph Transformer 비교군

---
