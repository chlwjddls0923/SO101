# 주제 B 정책 체크포인트 (코드와 이력이 이어지지 않는 독립 브랜치, 합치지 않음)

- `BCcond3_{C0raw,C0sysid,C1,C2}`: 최종 조건별 BC v3, 시드 0~9. 실물에 쓴 시드: C0raw seed2, C0sysid seed8, C1 seed2, C2 seed0
- `BCcond3_C2prov`: 실측 전 임시 C2. `BCcond_*`: BC v2. `_bccond_v1`: BC v1. `BC`: PPO 초기화용 BC
- 각 시드: final.zip(검증 최고 에폭), last.zip(마지막 에폭), vecnormalize.pkl, train_meta.json
- `C0raw`, `C0sysid`, `C1`: PPO v2 최종본 (시드 5개). `_ppo_v1`: PPO v1 최종본. 보조 결과이고 실물에는 쓰지 않았다.
- 올리지 않은 것: PPO 학습 중간 저장본(ppo_*_steps), best/last 중복본, 속도 측정, 옛 큐브/격자/보상 실험(_bench, _cube25, _grid026, _prealign, _reward_v1, _reward_v2).
- 쓰는 법: `git fetch origin topic-b-checkpoints && git archive origin/topic-b-checkpoints checkpoints | tar x` (코드 브랜치 topic-b-sim2real의 저장소 루트에서)
- 확인: `shasum -a 256 -c SHA256SUMS`
