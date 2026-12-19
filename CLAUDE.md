# solo-squash-ai

RL bot for Solo Squash (solosquash.com) that plays like a human. Same pattern as ../topsecret1: the game's own JS sim runs headless in Node, recurrent PPO in Python. Research only. README is title + disclaimer only.

## Rules

- Python through uv only: `uv sync`, `uv run <script>.py`. Node 22 runs the sim.
- This dev machine: smoke runs only (`--minutes` 3 or less, `--out runs/smoke`). Real training on the training PC (see ../openfrontai CLAUDE.md: i7-14700F 28 threads, 31.7 GB, RTX 5070).
- Optimize for simplicity and throughput, not polish.
- Never hand-edit pulled game code. The sim is loaded as the site ships it.
- Use CodeGraph (`codegraph_explore` with projectPath, or `codegraph explore "<query>"` in a shell) before grep/Read to find code, ours and the game's. `codegraph.json` forces the gitignored `game/current/*.js` into the index (vendor/prev/diff excluded). Index in `.codegraph/` (gitignored); `game.py pull` runs `codegraph sync` after a game update, `codegraph index` rebuilds.

## Why Node and not a Rust port

The game is ~115 plain unminified scripts on `globalThis.SQ`; 53 of them (physics, swings, sim, match, CPU opponent, referee...) have no browser globals and load as-is in Node `vm`. Measured: ~7.8k sim steps/s per core for CPU vs CPU (32x realtime at 240 Hz), ~16-17k ticks/s per worker process with the agent (~70x realtime). Profile: physics.js `fly`/`step` 34%, courtcraft.js (CPU planner) 16%, sim.js 15%. A Rust port would be 30k+ lines of physics, swing, referee and opponent logic that would drift from the live game on every update (it changes often); the sim already outruns what PPO on one GPU consumes. Not worth it.

## Layout

- `game.py pull`: downloads index.html + every `<script src>` in page order into `game/current` (old one to `game/prev`), `build` writes `game/current/sim.json` (scripts with no browser globals, in order), `diff` writes per-file unified diffs to `game/diff` and `game/diff.md` (`SIM` marks files the sim loads).
- `sim/game.mjs`: `load()` runs the `sim.json` scripts in Node (stubs `window`, `localStorage`), checks the SQ pieces exist, parses the shot keys from `ui.js` `KEYS.codes`. `rules()` = ranked settings (`SQ.STANDARD` + `SQ.UNAIDED`) with every assist off.
- `sim/worker.mjs`: N matches per Node process, JSON lines on stdin/stdout (obs as base64 float32). The agent is player 0 vs `SQ.Opponent` (a graded opponent or a named rival, `--grade`, `--span`, `--rivals`). One sim tick is exactly one frame step of main.js (`sim.update(1/240, input)`); key presses go through the same calls main.js makes (`sim.shot`, `sim.release`, `sim.holdPress`, `sim.stretchKey`, `sim.bounceBall`, `match.appeal`) and `input` is built like `readInput` (arrows held before a shot key within 130 ms aim it, others run).
- `common.py`: `Workers`, `Net` (obs norm -> MLP -> LSTMCell -> heads + value). Heads: run x (3), run z (3), shot key (none + 7), Shift, Space, F (let).
- `train.py`: recurrent PPO; opponent grade starts at `--grade` and goes up `--step` when the win rate over the last 200 matches reaches `--promote` (grade is saved in the checkpoint). `eval.py`: win rate, keys/s, stroke timing labels, reaction latency.
- `start.ps1` / `stop.ps1`: background training (resumes `runs/main/ckpt.pt`), log `runs/main/train.log`.

## No automatic timing

The game can time strokes for you. All of it is off, so the bot must time every swing by when it lets go of the shot key:
- `swing: 'manual'` (not `'assisted'`): a stroke starts on key release (`startManual`); no stroke is played for you when the ball arrives, no shadow swing.
- A serve key let go in the first half of the toss is a "tap" that the game times for you (`release`, `a.safe`). The worker never lets a shot key up before half the toss is gone (`releaseOk`).
- `footwork: 'off'`, `autoT: false`, `autoDive: false`, and `autoLunge: false` unless `--auto-lunge` (ranked allows Auto-lunge; it also auto-waits the racket for the lunge, `arm.wait`).
- Markers off (`timing`, `landing`, `stand`, `letCue`); the obs never contains the game's predicted contact point (`sim.pred`, `p.spot`, `p.ideal`).

## Human model (sim/worker.mjs `human()`)

Sampled per match, so every match is a slightly different person:
- Sight: the obs is what was on screen `see` = 32-46 ticks (133-192 ms) ago, +-1.5-3.5 ticks jitter per decision. Ball and opponent positions get noise; velocities are differences over 50 ms of what was seen. Only positions, swing phase and a few flags: no ball spin, no predicted path.
- Fingers: the policy picks the wanted key set every `--skip` 12 ticks (50 ms). Each change lands after `motor` 10-22 ticks (42-92 ms) + jitter, a held key stays down at least `hold` ticks (58-92 ms), a released key can't be re-pressed for `repress` ticks, all changes share a token bucket (7-11 per second, burst 4). Each key change costs `RW.key`.
- Variability: actions are sampled from the policy (never greedy in play), plus the per-match human parameters.
- Visible-cue reaction is ~180-330 ms. `react` in the log/eval = first move key after an opponent stroke, counting only moves decided after the stroke; below ~180 ms is a guess, not a reaction.

## Updating (game patch)

1. `uv run game.py pull` (pulls, rebuilds sim.json, diffs). Read `game/diff.md`, especially `SIM` files and `ui.js` key changes.
2. Smoke: `uv run train.py --minutes 2 --workers 4 --out runs/smoke`. `game load: missing ...` names what broke.
3. If the obs layout in `worker.mjs` changes, `--resume` refuses: retrain or widen the first Linear by hand.
4. `.\stop.ps1`, `.\start.ps1`.
