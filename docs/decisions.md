# Decision log

Each entry: date, decision, alternatives considered, reason. Explain-back answers from the learning loop go under the stage they belong to, in Ganesh's own words.

## Decisions

| Date | Decision | Alternatives | Reason |
| --- | --- | --- | --- |
| 2026-12-02 | Project renamed SignalIQ → Telltale (provisional) | Headroom, Prognos, Wearline | Covers both detection and explanation |
| 2026-12-02 | SKAB for anomaly detection; NAB out of v1 | NAB, both | SKAB is multivariate (8 sensors), one anomaly per file makes clean splits; NAB is mostly univariate with its own window scoring |
| 2026-12-02 | Stage 0 (data audit, frozen splits) added | Start at stage 1 | Locks test sets before any modelling; records ground-truth ownership |
| 2026-12-02 | Claude Code writes core logic; Ganesh verifies | Ganesh writes core once (PDF) | Handoff rule; learning through prediction, walkthrough and explain-back |
| 2026-12-02 | Public GitHub repo from day one | Private until later | Visible process; nothing private in it |
| 2026-12-02 | Python 3.12 + uv | venv + pip | Lockfile gives exact reproducibility; fast |
| 2026-12-02 | ruff + pytest | — | Standard, small |
| 2026-12-02 | `main` / `dev` + ticket branches; PR per ticket into `dev`, `dev` → `main` per stage, tagged `stage-N` | Trunk-based | `main` always shows reviewed, stage-complete work |
| 2026-12-02 | Tickets `TAT-NN` on one shared counter as GitHub Issues, milestones per stage. Parent ticket = branch + PR; sub-tickets (next numbers) = commits; next parent takes the next free number | Separate counters; conventional commits; backlog.md table | Jira-style parent/sub-task traceability from commit to ticket to stage; every ID unique and ordered |
| 2026-12-02 | Commits `TAT-NN: <Short title>: <description>` using the sub-ticket ID; PRs titled with the parent; merge commits into `dev` | Squash merge | Squash would erase sub-ticket IDs from `dev` history |
| 2026-12-02 | Ganesh makes every commit; Claude Code stops after each sub-ticket and suggests a message | Claude Code commits | Every change is reviewed before it enters history |
| 2026-12-02 | Merged branches are kept, not deleted | Delete after merge | Visible record; history is complete either way with merge commits |
| 2026-12-02 | Setup milestone before stage 0: TAT-01 docs and architecture (TAT-02…05), TAT-06 project skeleton | Skeleton inside stage 0 | Stage 0 starts directly with data work |
| 2026-12-02 | MIT license for the code; datasets not committed and keep their own terms | Apache 2.0 | Simple, widely recognized; no patent concerns for a portfolio. SKAB's GPL v3.0 applies only if its data or code is redistributed, so no SKAB code is copied in |
| 2026-12-02 | Markdown PRD in `docs/PRD.md` is the master copy | Claude Doc | Work happens in VS Code; one source of truth |
| 2026-12-02 | Stage 0 dependencies: pandas, numpy | None | Data loading |
| 2026-12-03 | Stage 0 dev dependencies: matplotlib, ipykernel | None | Exploration notebooks and plots |

## Explain-back

### Stage 0

_(answers go here)_
