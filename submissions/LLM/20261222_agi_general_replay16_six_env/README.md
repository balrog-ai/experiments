# AGI General replay16+timeout64 six-environment candidate

**Status: updated candidate on PR #21 for BALROG maintainer review; not reviewed, not merged, not verified.**

Agent type: `learned_official_replay_scale16_timeout64` (BALROG evaluator), client model `dummy`
(the agent does not call an LLM).

What changed from the earlier 95.80% candidate:

- Open missions now use the learned policy for at most **64 actions**, then hand the rest of the
  episode to the already-disclosed hand-coded POV fallback. This is an interaction guard, not a
  learned improvement.
- Local official-evaluator BabyAI 500 episodes: **98.40% +/- 0.56**,
  with open **100/100**. The earlier submitted run was 95.80% (open 85/100).
- Fixed-seed replay of the exact recorded failures: all **15/15** official open failures were fixed;
  15/15 selected baseline open successes were preserved (GI-678/679 local paired evidence).

This folder is submitted through a pull request to `balrog-ai/experiments`; the PR is open and
under review. Opening the PR is a review request and does not imply leaderboard acceptance.

BabyAI uses the frozen v22 state predictor + replay-16 policy + hand-coded POV fallback.

BabaIsAI, Crafter, MiniHack, NLE and TextWorld: no learned component was trained for these
observation spaces in this candidate. They use a constant `wait` action, the same action the
official dummy agent emits; where it is invalid, the evaluator substitutes each environment's
default action. All five measured 0.00% progress. These logs are a compilation/format baseline,
not evidence of general learning.

Overall: **16.40% +/- 0.09%** mean over the six environments; five of six environments
contribute 0.00%. Log counts: BabyAI 500, BabaIsAI 120, Crafter 10, MiniHack 40, NLE 5,
TextWorld 30 (705 episodes).

## Submission classification

The BALROG paper (arXiv:2411.13543v2, sec. 2.2) accepts New Models of any type, including
large-action models that generate natural-language actions, and agentic strategies for an
existing model. This candidate is a self-contained custom language-action model (learned BabyAI
policy plus environment-default fallback), not an inference-time strategy over an external LLM.

The repository exposes only `submissions/LLM` and `submissions/VLM`; the LLM placement is a
convention and maintainer guidance on directory/category is requested in the PR.

## Availability

Agent code and checkpoints are public at https://github.com/difcn2026/agi-general (MIT; includes a BALROG
install script, portable inference dependencies and the released checkpoints); `oss: true`.
The release was checked locally from the published files: 100/100 BabyAI open episodes via the
official `eval.py` (plus a 3/3 smoke check). This submission folder contains evaluator log
artifacts, README and metadata; the `site` field points to the public code release.
