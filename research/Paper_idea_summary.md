# Flow Matching 기반 범용 정책과 SPC 기반 로봇별 실행기를 결합한 Cross-Embodiment 제어 연구

## 1. 연구 배경

로봇 정책을 학습할 때 일반적으로 각 로봇의 관절 구조와 action space에 맞는 demonstration이 필요하다. 그러나 로봇마다 자유도, 관절 제한, 동역학 및 제어 인터페이스가 다르기 때문에 새로운 로봇이 추가될 때마다 데이터를 다시 수집하고 정책을 재학습해야 한다.

기존 General Policy Composition(GPC)은 Flow Matching 기반 생성 정책과 Sampling-based Predictive Control(SPC)을 결합하여, 생성 정책이 좋은 action distribution을 제공하고 SPC가 이를 반복적으로 개선하는 구조를 제안하였다. 그러나 기존 GPC는 특정 로봇의 joint action space에서 정책을 학습하기 때문에 다음과 같은 한계가 있다.

* 로봇별 관절 차원과 action distribution이 다르면 동일 정책을 공유하기 어렵다.
* 새로운 embodiment에 적용하려면 정책을 다시 학습해야 한다.
* 시뮬레이션 성능은 검증되었으나 실제 로봇에 적용하기 위한 sim-to-real 구조가 충분히 고려되지 않았다.
* 실행 단계에서 모델 오차와 외란을 어떻게 보정할 것인지 명확하지 않다.

본 연구에서는 GPC의 생성 정책과 최적제어 구조를 유지하면서, 로봇별 joint action이 아닌 공통 task-space motion을 Flow Matching 정책이 생성하도록 확장하고자 한다.

---

## 2. 연구 문제

본 연구가 해결하고자 하는 핵심 문제는 다음과 같다.

> 서로 다른 로봇의 SPC가 생성한 최적 trajectory를 공통 task-space 표현으로 학습하면, 하나의 Flow Matching 정책을 여러 embodiment에서 공유할 수 있는가?

이를 위해 전체 정책을 다음 두 부분으로 분리한다.

[
\text{General Policy}
+
\text{Robot-Specific Controller}
]

* **General Policy:** 로봇에 독립적인 task-space motion 또는 interaction intent 생성
* **Robot-Specific Controller:** 각 로봇의 기구학, 동역학 및 제약조건을 고려하여 실제 joint action 생성

이는 task semantic과 action semantic을 분리하여, 작업에 대한 지식은 공유하면서 실제 실행 방법은 각 로봇 모델에 맡기는 구조이다.

---

## 3. 기존 연구 방향과 한계

### 3.1 GPC

GPC는 Flow Matching 정책이 action proposal을 생성하고, SPC가 비용함수를 최소화하도록 action sequence를 개선한다.

[
U_{\mathrm{FM}}
\rightarrow
U_{\mathrm{SPC}}^*
]

그러나 기존 구조에서는 Flow Matching과 SPC가 모두 특정 로봇의 joint action space에서 동작하기 때문에 cross-embodiment 확장이 어렵다.

### 3.2 X-Sim

X-Sim은 인간의 손동작이 아니라 물체의 trajectory를 공통 task specification으로 사용하고, 시뮬레이션 RL이 target robot에 적합한 action을 탐색한다.

이 연구에서 참고할 부분은 다음과 같다.

* 작업 목표와 로봇별 실행 방법의 분리
* 물체 trajectory를 이용한 robot-independent reward 구성
* simulation에서 robot-specific action dataset 생성
* synthetic data를 실제 실행용 생성 정책으로 증류
* real–sim observation alignment를 통한 sim-to-real 보정

다만 새로운 로봇마다 RL과 Diffusion Policy를 다시 학습해야 한다.

### 3.3 KITE

KITE는 contact intent를 공통 표현으로 사용하고 로봇별 kinematic decoder를 둔다.

그러나 decoder가 기구학만을 고려하므로 다음 요소를 직접 처리하기 어렵다.

* 장애물
* 동역학
* 마찰과 접촉력
* 토크 및 속도 제한
* 외란과 모델 불확실성

본 연구에서는 로봇별 neural decoder 대신 SPC/MPC를 model-specific decoder로 사용하는 방향을 고려한다.

---

## 4. 연구 목표

본 연구의 목표는 다음과 같다.

1. 서로 다른 로봇의 joint action을 공통 task-space motion representation으로 변환한다.
2. 로봇별 SPC가 생성한 최적 trajectory를 이용해 하나의 공유 Flow Matching 정책을 학습한다.
3. 실행 단계에서 Flow Matching이 생성한 trajectory를 로봇별 SPC가 실시간으로 보정한다.
4. SPC 비용함수를 Flow Matching 학습 가중치 또는 RL reward로 활용한다.
5. DOB, residual dynamics model 또는 residual RL을 이용해 sim-to-real dynamics gap을 줄인다.
6. 새로운 로봇의 task demonstration 없이 로봇 모델만으로 정책을 적용할 가능성을 검증한다.

---

## 5. 핵심 연구 가설

### 가설 1

Joint-space trajectory보다 task-space trajectory를 학습하는 것이 cross-embodiment transfer에 유리할 것이다.

### 가설 2

Flow Matching이 생성한 trajectory를 SPC가 실시간으로 보정하면 Flow-only 정책보다 장애물, 제약조건 및 OOD 상황에서 강건할 것이다.

### 가설 3

모든 trajectory를 동일하게 학습하는 것보다 SPC 비용에 따라 가중치를 부여하는 Cost-Weighted Flow Matching이 더 좋은 motion distribution을 학습할 것이다.

### 가설 4

실제 환경에서는 Flow Policy를 직접 RL로 보정하는 것보다 SPC와 DOB 또는 learned residual을 계층적으로 결합하는 것이 더 안정적일 것이다.

---

## 6. 제안 방법론

## 6.1 로봇별 SPC Teacher

각 로봇 (e)는 서로 다른 동역학을 가진다.

[
x_{t+1}^{e}=f_e(x_t^e,u_t^e)
]

각 로봇에 대해 SPC 또는 MPPI가 다음 최적화 문제를 푼다.

[
U_e^*
=====

\arg\min_{U_e}J_e(U_e;x_0,g)
]

비용함수는 공통 task cost와 robot-specific cost로 분리한다.

[
J_e
===

J_{\mathrm{task}}
+
J_{\mathrm{robot}}^{e}
]

공통 task cost에는 다음 항목을 포함한다.

[
J_{\mathrm{task}}
=================

J_{\mathrm{goal}}
+
J_{\mathrm{object}}
+
J_{\mathrm{collision}}
+
J_{\mathrm{contact}}
]

로봇별 cost와 constraint에는 다음 항목을 포함한다.

[
J_{\mathrm{robot}}^e
====================

J_{\mathrm{joint}}
+
J_{\mathrm{torque}}
+
J_{\mathrm{velocity}}
+
J_{\mathrm{smooth}}
+
J_{\mathrm{singularity}}
]

SPC는 각 로봇에 실행 가능한 robot-specific trajectory를 생성하는 teacher 역할을 한다.

---

## 6.2 공통 Motion Representation

각 로봇에서 생성된 joint trajectory를 forward kinematics와 object-state mapping을 통해 공통 표현으로 변환한다.

[
U_e^*
\xrightarrow{FK_e}
Y^*
]

초기 연구에서는 다음 task-space 표현을 사용한다.

[
Y_t
===

[
\Delta p_{\mathrm{EE}},
\Delta R_{\mathrm{EE}}
]
]

조작 작업으로 확장할 경우 다음 정보를 추가할 수 있다.

[
Y_t
===

[
\Delta x_{\mathrm{EE}},
x_{\mathrm{object}},
c_{\mathrm{contact}},
f_{\mathrm{desired}}
]
]

여기서:

* (\Delta x_{\mathrm{EE}}): end-effector motion
* (x_{\mathrm{object}}): 목표 object motion
* (c_{\mathrm{contact}}): 접촉 위치 및 방향
* (f_{\mathrm{desired}}): 목표 접촉력 또는 wrench

1차 연구에서는 복잡도를 줄이기 위해 Cartesian end-effector delta를 공통 표현으로 사용한다.

---

## 6.3 Shared Flow Matching Policy

Flow Matching 정책은 현재 관측과 task goal을 입력받아 미래의 공통 motion trajectory를 생성한다.

[
\pi_\theta:
(o_t,g,Y_{t-1})
\rightarrow
Y_{t:t+H}
]

Flow Matching은 하나의 deterministic trajectory만 예측하는 것이 아니라 여러 가능한 motion mode를 표현할 수 있다.

예를 들어 장애물을 회피할 때 다음과 같은 multimodal trajectory를 생성할 수 있다.

* 장애물 왼쪽으로 회피
* 장애물 오른쪽으로 회피
* 장애물 위쪽으로 회피

---

## 6.4 Cost-Weighted Flow Matching

SPC가 생성한 trajectory를 모두 동일한 정답으로 취급하지 않고, 비용이 낮은 trajectory에 높은 가중치를 부여한다.

[
w_i
===

\frac{\exp(-J_i/\lambda)}
{\sum_j\exp(-J_j/\lambda)}
]

Flow Matching loss는 다음과 같이 구성한다.

[
\mathcal L_{\mathrm{CWFM}}
==========================

\sum_i
w_i
\left|
v_\theta(Y_i,t,o)
-----------------

v^*(Y_i,t)
\right|^2
]

이 방식의 장점은 다음과 같다.

* 별도의 critic 없이 SPC cost 활용 가능
* 기존 GPC 학습 구조를 크게 변경하지 않음
* 성능이 낮은 trajectory의 영향을 줄일 수 있음
* RL보다 안정적인 초기 학습 가능

따라서 본 연구의 1차 학습 방식으로 Cost-Weighted Flow Matching을 사용한다.

---

## 6.5 실행 단계

실행 단계에서는 Flow Matching이 공통 motion trajectory를 생성하고, 로봇별 SPC가 이를 실제 joint action으로 변환하고 보정한다.

[
o_t,g
\xrightarrow{\text{Flow Matching}}
Y_{t:t+H}
]

[
Y_{t:t+H},x_t^e
\xrightarrow{\text{SPC}*e}
U*{t:t+H}^{e}
]

[
u_t^e
=====

U_{t}^{e}
]

SPC 비용함수에는 Flow trajectory와의 차이를 나타내는 reference cost를 추가한다.

[
J_{\mathrm{reference}}
======================

\sum_{k=0}^{H}
\left|
FK_e(x_{t+k})-Y_{t+k}^{\mathrm{FM}}
\right|^2
]

SPC는 Flow trajectory를 그대로 복사하지 않고 다음 조건을 만족하도록 수정한다.

* 충돌 회피
* 관절 제한
* 속도와 토크 제한
* 로봇 동역학
* 현재 상태 변화
* 외란 및 payload 변화

따라서 SPC는 robot-specific decoder이자 online correction module의 역할을 수행한다.

---

## 6.6 Online 보정 구조

세 가지 구조를 비교한다.

### 구조 A: Flow Only

[
\text{Flow Policy}
\rightarrow
\text{IK}
\rightarrow
\text{Robot}
]

가장 단순하지만 모델 오차와 제약조건 대응이 어렵다.

### 구조 B: Flow + SPC

[
\text{Flow Policy}
\rightarrow
\text{SPC Refinement}
\rightarrow
\text{Robot}
]

명시적인 모델과 제약조건을 이용해 실시간으로 trajectory를 보정한다.

### 구조 C: Flow + SPC + Residual Compensation

[
u_t
===

u_t^{\mathrm{SPC}}
+
\Delta u_t
]

Residual compensation에는 다음 방법을 비교할 수 있다.

* DOB
* Learned residual dynamics model
* Residual RL policy
* DOB + learned residual

1차 연구에서는 기존 연구 경험을 활용해 DOB를 사용하고, 이후 residual RL로 확장한다.

---

## 7. RL 활용 방안

RL은 전체 Flow Policy를 처음부터 학습하는 방식보다 제한적인 용도로 사용하는 것이 적절하다.

### 7.1 MPC 비용함수를 RL reward로 변환

[
r_t
===

-\ell(x_t,u_t)
]

예를 들어:

[
r_t
===

-w_gJ_{\mathrm{goal}}
-w_cJ_{\mathrm{collision}}
-w_uJ_{\mathrm{control}}
-w_sJ_{\mathrm{smooth}}
]

단, 충돌과 관절 제한은 reward penalty로만 처리하지 않고 MPC의 hard constraint 또는 safety layer로 유지한다.

### 7.2 Flow Policy RL Fine-Tuning

Flow Matching으로 사전학습한 후 MPC cost를 reward로 사용해 정책을 미세조정한다.

[
\pi_{\mathrm{FM}}
\rightarrow
\pi_{\mathrm{FM+RL}}
]

### 7.3 Residual RL

RL은 전체 action을 생성하지 않고 SPC가 보정하지 못한 residual action만 출력한다.

[
\Delta u_t^{\mathrm{RL}}
========================

\pi_{\mathrm{res}}(x_t,e_t,\hat d_t)
]

안정성을 위해 residual action의 크기를 제한한다.

[
|\Delta u_t^{\mathrm{RL}}|
\leq
\delta_{\max}
]

본 연구에서는 RL을 2차 확장 연구로 두고, 1차 연구에서는 SPC correction과 Cost-Weighted Flow Matching을 우선 검증한다.

---

## 8. Sim-to-Real 적용 방법

## 8.1 Domain Randomization

시뮬레이션 학습에서 다음 요소를 무작위화한다.

* link mass와 inertia
* joint friction
* actuator gain
* control delay
* payload
* 센서 noise
* 카메라 위치
* 물체 마찰계수
* 외부 disturbance

이를 통해 Flow Policy와 SPC가 일정 범위의 모델 변화에 강건하도록 한다.

## 8.2 DOB 기반 외란 보상

실제 dynamics와 simulation dynamics의 차이를 lumped disturbance로 본다.

[
d_t
===

## f_{\mathrm{real}}(x_t,u_t)

f_{\mathrm{sim}}(x_t,u_t)
]

DOB가 이를 추정하여 nominal SPC action을 보정한다.

[
u_t^{\mathrm{cmd}}
==================

u_t^{\mathrm{SPC}}
+
\hat d_t
]

## 8.3 Online Residual Dynamics Learning

실제 transition을 이용해 simulation model의 residual을 학습한다.

[
\Delta f_\phi(x_t,u_t)
======================

## x_{t+1}^{\mathrm{real}}

f_{\mathrm{sim}}(x_t,u_t)
]

SPC의 prediction model을 다음과 같이 수정한다.

[
\hat f(x,u)
===========

f_{\mathrm{sim}}(x,u)
+
\Delta f_\phi(x,u)
]

이 방식은 action을 직접 수정하는 residual RL보다 모델 오차를 명시적으로 보정할 수 있다는 장점이 있다.

---

## 9. 실험 계획

## 9.1 로봇 Embodiment

초기 시뮬레이션에서는 기존에 사용한 다음 로봇을 활용한다.

* Lite6
* UR5
* Franka Panda

세 로봇은 자유도, link 길이 및 workspace가 다르므로 cross-embodiment 성능을 검증하기 적절하다.

## 9.2 작업

### Task 1: Random Target Reaching

* 임의의 Cartesian target 도달
* 기본 cross-embodiment 성능 검증

### Task 2: Obstacle Avoidance Reaching

* 정적·동적 장애물이 존재하는 환경
* Flow의 multimodal trajectory와 SPC correction 검증

### Task 3: Pick-and-Place

* object trajectory와 contact를 포함하는 manipulation task
* 후속 확장 단계에서 수행

## 9.3 비교 방법

1. Robot-specific GPC
2. Joint-space Shared Flow
3. Task-space Shared Flow + IK
4. Task-space Shared Flow + SPC
5. Task-space Shared Flow + SPC + DOB
6. Task-space Shared Flow + SPC + Residual RL
7. Cost-Weighted Flow Matching
8. 새로운 로봇에 대한 zero-shot 또는 few-shot adaptation

## 9.4 평가 지표

### 작업 성능

* Success rate
* End-effector tracking error
* Object goal error
* Collision rate

### 제어 성능

* Joint limit violation
* Torque and velocity violation
* Control smoothness
* Energy consumption

### 계산 성능

* Flow inference time
* SPC solve time
* 전체 control latency
* Worst-case computation time

### Cross-Embodiment 성능

* Source robot 학습 후 target robot 성능
* Robot-specific demonstration 수
* 새로운 로봇 adapter 학습 비용
* Zero-shot 대비 few-shot 향상률

### Sim-to-Real 성능

* Simulation과 실제 환경의 tracking error 차이
* Payload 및 friction 변화에 대한 강건성
* DOB 또는 residual 적용 전후 성능
* 실제 환경에서 필요한 추가 데이터량

---

## 10. Ablation Study

각 구성 요소의 효과를 확인하기 위해 다음 실험을 수행한다.

### 공통 action representation

* Joint action
* Cartesian delta
* Object motion
* Contact-aware motion

### Flow 학습 방식

* 일반 Flow Matching
* Cost-Weighted Flow Matching
* SPC correction dataset 재학습
* RL fine-tuned Flow Matching

### 실행 보정 방식

* 보정 없음
* IK
* SPC
* SPC + DOB
* SPC + residual dynamics
* SPC + residual RL

### Sim-to-Real 구성

* Domain randomization 없음
* Domain randomization
* Domain randomization + DOB
* Domain randomization + learned residual

---

## 11. 예상 Novelty

본 연구의 예상 기여는 다음과 같다.

1. **로봇별 joint policy 대신 공통 task-space Flow Matching policy를 제안한다.**

2. **로봇별 SPC를 teacher와 online action decoder로 동시에 활용한다.**

3. **SPC 비용을 Flow Matching 학습 가중치로 사용하는 Cost-Weighted Flow Matching 구조를 제안한다.**

4. **Task semantic은 Flow Policy가 담당하고, 로봇별 action semantic과 물리 제약은 SPC가 담당하도록 구조적으로 분리한다.**

5. **Flow–SPC–DOB 또는 residual 구조를 통해 cross-embodiment와 sim-to-real 문제를 하나의 계층적 제어 구조에서 다룬다.**

핵심적으로 다음 구조를 목표로 한다.

[
\boxed{
\text{Shared Flow Policy}
+
\text{Robot-Specific SPC}
+
\text{Online Residual Compensation}
}
]

---

## 12. 예상 한계와 위험 요소

### 공통 표현의 정보 손실

Cartesian delta만으로는 접촉력이나 dexterous manipulation의 의미를 충분히 표현하지 못할 수 있다.

### SPC 계산량

각 control step에서 SPC를 수행하면 실시간 연산 부담이 발생할 수 있다.

### 모델 오차

로봇별 dynamics model이 부정확하면 SPC correction 성능이 감소할 수 있다.

### 로봇별 비용함수 설계

비용함수와 constraint를 로봇마다 조정해야 한다면 완전한 general policy라고 보기 어려울 수 있다.

### 연구 범위 과대화

Cross-embodiment, Flow Matching, RL, online control, sim-to-real을 동시에 수행하면 연구 범위가 지나치게 커질 수 있다.

따라서 연구를 단계적으로 진행해야 한다.

---

## 13. 단계별 연구 계획

### 1단계: Cross-Embodiment GPC

* Lite6, UR5, Franka에서 SPC trajectory 생성
* Joint trajectory를 Cartesian delta로 변환
* Shared Flow Matching Policy 학습
* Robot-specific GPC와 성능 비교

### 2단계: Flow + SPC Online Correction

* Flow trajectory를 reference로 사용하는 SPC 구성
* 장애물과 관절 제한 환경에서 실험
* Flow-only, Flow+IK, Flow+SPC 비교

### 3단계: Cost-Weighted Flow Matching

* SPC trajectory의 cost 기반 weighting
* 일반 Flow Matching과 학습 효율 및 성공률 비교
* SPC correction 데이터를 반복적으로 재학습

### 4단계: Sim-to-Real

* Domain randomization 적용
* UR5 또는 Franka 실제 로봇 배포
* Flow+SPC와 Flow+SPC+DOB 비교

### 5단계: RL 확장

* MPC 비용 기반 Flow Policy RL fine-tuning
* Residual RL과 residual dynamics model 비교
* 반복 실행을 통한 online adaptation 검증

---

## 14. 1차 연구 범위 제안

전체 아이디어를 한 번에 구현하기보다 1차 논문의 범위를 다음으로 제한한다.

> **서로 다른 로봇의 SPC가 생성한 trajectory를 Cartesian task space에서 공유하고, 하나의 Flow Matching 정책과 로봇별 SPC를 결합하여 cross-embodiment trajectory generation을 수행한다.**

1차 연구의 핵심 구성은 다음과 같다.

[
\text{Robot-Specific SPC Data}
\rightarrow
\text{Common Task-Space Dataset}
\rightarrow
\text{Shared Flow Matching}
\rightarrow
\text{Robot-Specific SPC Execution}
]

1차 연구에서는 RL과 실제 로봇 적용을 제외하거나 보조 실험으로 제한한다. 이후 연구에서 Cost-Weighted Flow, residual RL, DOB 및 sim-to-real을 단계적으로 추가한다.

---

## 15. 최종 연구 질문

> **로봇별 최적제어기가 생성한 실행 가능한 trajectory를 공통 task-space motion distribution으로 학습하고, 이를 다시 로봇별 최적제어기로 실행하면 새로운 embodiment에 대한 데이터 요구량을 줄이면서도 물리적 제약과 강건성을 유지할 수 있는가?**
