# 주제 B 정책 체크포인트 (코드와 이력이 이어지지 않는 독립 브랜치, 합치지 않음)

- `BCcond3_{C0raw,C0sysid,C1,C2}`: 최종 조건별 BC v3, 시드 0~9. 실물에 쓴 시드: C0raw seed2, C0sysid seed8, C1 seed2, C2 seed0
- `BCcond3_C2prov`: 실측 전 임시 C2. `BCcond_*`: BC v2. `_bccond_v1`: BC v1. `BC`: PPO 초기화용 BC
- 각 시드: final.zip(검증 최고 에폭), last.zip(마지막 에폭), vecnormalize.pkl, train_meta.json
- PPO 계열 체크포인트는 여기에 없다.
- 쓰는 법: `git fetch origin topic-b-checkpoints && git archive origin/topic-b-checkpoints checkpoints | tar x` (코드 브랜치 topic-b-sim2real의 저장소 루트에서)
- 확인: `shasum -a 256 -c SHA256SUMS`
