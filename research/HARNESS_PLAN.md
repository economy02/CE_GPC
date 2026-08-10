# HARNESS_PLAN.md — 하네스 기반 진행 준비

> 목적: 연구 구현을 한 번에 크게 붙이지 않고, 각 단계가 숫자와 그림으로
> 검증되도록 작은 harness를 먼저 만든다.

---

## 현재 확정한 1차 연구 구조

```text
robot-specific MPPI/SPC teacher
-> common task-space trajectory dataset
-> shared Flow Matching policy
-> robot-specific MPPI/SPC executor
```

핵심 표현:

```text
Y_k = p_EE,t+k - p_EE,t
```

즉, 공통 궤적 표현은 현재 end-effector 위치 기준의 미래 Cartesian reference
trajectory다. 실행 시에는 다음처럼 복원한다.

```text
p_ref,k = p_EE,t + Y_k
```

MPPI/SPC는 복원된 reference를 tracking cost로 사용한다.

```text
J_ref = sum_k ||p_EE(x_k) - p_ref,k||^2
```

---

## Harness 1 — Teacher MPPI Evaluation

예상 파일:

```text
examples/evaluate_teacher_mppi.py
```

상태:

```text
implemented
```

목적:

```text
Lite6, UR5e, Franka에서 pure MPPI teacher 품질을 숫자로 고정한다.
```

입력:

```text
--robot {lite6,ur5e,franka,all}
--num-episodes
--planning-horizon
--num-samples
--target-mode fixed|random
--output
```

출력 지표:

```text
success_rate
final_ee_error
time_to_reach
trajectory_length
control_smoothness
mean_cost
solve_time
```

완료 기준:

```text
세 로봇의 pure MPPI reaching 성능이 CSV/JSON으로 저장된다.
```

기본 실행:

```bash
conda run -n gpc python examples/evaluate_teacher_mppi.py \
  --robot all \
  --episodes 20 \
  --max-steps 200 \
  --num-samples 64 \
  --planning-horizon 20 \
  --csv recordings/teacher_mppi_eval.csv \
  --json recordings/teacher_mppi_summary.json
```

빠른 smoke 실행:

```bash
conda run -n gpc python examples/evaluate_teacher_mppi.py \
  --robot lite6 \
  --episodes 1 \
  --max-steps 1 \
  --num-samples 2 \
  --planning-horizon 2 \
  --csv /tmp/teacher_smoke.csv \
  --json /tmp/teacher_smoke.json
```

---

## Harness 2 — Task-Space Dataset Collection

예상 파일:

```text
examples/collect_task_space_dataset.py
```

목적:

```text
MPPI best rollout을 common task-space dataset으로 변환한다.
```

저장 포맷:

```text
obs: [N, obs_dim]
y: [N, H, 3]
ee_pos: [N, H, 3]
goal: [N, 3]
robot_id: [N]
cost: [N]
success: [N]
```

기본 target:

```text
y[k] = ee_pos[k] - ee_pos[0]
```

완료 기준:

```text
Lite6, UR5e, Franka dataset이 같은 schema의 .npz로 저장된다.
```

---

## Harness 3 — Representation Sanity Plot

예상 파일:

```text
examples/plot_task_space_dataset.py
```

목적:

```text
학습 전에 Y 표현이 실제로 목표 방향의 유효한 궤적인지 확인한다.
```

확인 항목:

```text
Y shape
robot별 workspace 분포
target error 감소 여부
trajectory drift
cost distribution
success/failure split
```

완료 기준:

```text
representation별 sanity plot과 summary가 생성된다.
```

---

## Harness 4 — Task-Space Flow Training

예상 파일:

```text
examples/train_task_space_flow.py
```

목적:

```text
shared Flow policy가 current-relative EE reference trajectory를 학습하는지 확인한다.
```

검증 순서:

```text
Lite6 overfit
UR5e overfit
Franka overfit
3 robots mixed training
leave-one-robot-out training
```

완료 기준:

```text
generated Y가 target 방향으로 향하고 validation loss가 안정적으로 감소한다.
```

---

## Harness 5 — IK Decoder Evaluation

예상 파일:

```text
examples/evaluate_task_space_ik.py
```

목적:

```text
task-space representation이 direct joint transfer보다 유리한지 빠르게 확인한다.
```

비교:

```text
direct joint transfer
task-space reference + DLS Jacobian IK
```

완료 기준:

```text
task-space IK baseline의 성공/실패 모드가 정리된다.
```

---

## Harness 6 — Flow Reference + MPPI Tracking

예상 파일:

```text
examples/evaluate_flow_mppi_tracking.py
```

목적:

```text
Flow가 만든 p_ref를 robot-specific MPPI/SPC가 안정적으로 tracking하는지 확인한다.
```

제어 cost:

```text
J = w_ref * J_ref + w_goal * J_goal + J_robot
```

비교:

```text
pure MPPI
joint-space policy-only
bootstrapped MPPI
task-space Flow + IK
task-space Flow + MPPI/SPC
```

완료 기준:

```text
Flow + MPPI/SPC가 policy-only보다 near-goal 안정성이 좋다.
```

---

## Harness 7 — Leave-One-Out Evaluation

예상 파일:

```text
examples/evaluate_leave_one_out.py
```

목적:

```text
1차 논문의 핵심 cross-embodiment 결과를 생성한다.
```

실험:

```text
Lite6 + UR5e -> Franka
Lite6 + Franka -> UR5e
UR5e + Franka -> Lite6
```

완료 기준:

```text
success rate, final EE error, time-to-reach, smoothness, latency 표가 생성된다.
```

---

## 바로 다음 작업

첫 구현 대상:

```text
examples/evaluate_teacher_mppi.py
```

이유:

```text
teacher controller 품질이 고정되어야 dataset과 policy 결과를 해석할 수 있다.
```

그 다음:

```text
examples/collect_task_space_dataset.py
examples/plot_task_space_dataset.py
```
