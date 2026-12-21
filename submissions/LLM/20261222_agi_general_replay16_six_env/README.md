# AGI General replay16 six-environment candidate

**Status: submitted for BALROG maintainer review; not reviewed, not merged, not verified.**

Agent type: `learned_official_replay_scale16` (BALROG evaluator), client model `dummy`
(the agent does not call an LLM).

This folder was submitted through a pull request to `balrog-ai/experiments`.
Opening the PR is a review request; it does not imply leaderboard acceptance.

What it does:

- BabyAI: frozen v22 state predictor + replay-16 policy + hand-coded POV fallback
  for open/sequence/PutNext missions. Official BALROG BabyAI 500 episodes: 95.80% +/- 0.90
  (GI-507), using the same agent.type and unchanged BabyAI action path.
- BabaIsAI, Crafter, MiniHack, NLE, TextWorld: no learned component was trained for
  these observation spaces in this candidate. They use a constant `wait` action, the
  same action the official dummy agent emits; where it is invalid, the evaluator
  substitutes each environment's default action. All five measured 0.00% progress.
  These logs are a compilation/format baseline, not evidence of general learning.

Overall: 15.97% +/- 0.15% mean over the six environments; **five of six environments
are env-default fallbacks and contribute 0.00%**. Log counts: BabyAI 500,
BabaIsAI 120, Crafter 10, MiniHack 40, NLE 5, TextWorld 30.

## Submission classification

The BALROG paper (arXiv:2411.13543v2, sec. 2.2) accepts **New Models** of
any type, explicitly including large-action models (LAMs), provided they
generate actions in natural language. It also accepts inference-time
**Agentic Strategies** for an existing model. This candidate is a
self-contained custom language-action model (learned BabyAI policy plus
environment-default fallback), not an inference-time strategy over an
external LLM, so it is being submitted for consideration as a New Model.

The official submission page and the current BALROG/experiments repository
expose only `submissions/LLM` and `submissions/VLM` directories. Mapping this
custom LAM to the language-only `LLM` directory is a convention, not a
confirmed eligibility decision. Maintainer guidance on the correct directory
or category is requested in the PR.

## Availability

Agent code and checkpoints are not published in a public repository here;
`oss: false`. This submission contains the evaluator log artifacts, README and
metadata only. The `site` field points to this candidate folder on the fork
branch used by the PR.
