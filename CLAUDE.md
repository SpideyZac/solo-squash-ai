# solo-squash-ai

RL bot for Solo Squash (solosquash.com) that plays like a human. Same pattern as ../topsecret1: the game's own JS sim runs headless in Node, recurrent PPO in Python. Research only. README is title + disclaimer only.

## Rules

- Python through uv only: `uv sync`, `uv run <script>.py`. Node 22 runs the sim.
- This dev machine: smoke runs only (`--minutes` 3 or less, `--out runs/smoke`). Real training on the training PC (see ../openfrontai CLAUDE.md: i7-14700F 28 threads, 31.7 GB, RTX 5070).
- Optimize for simplicity and throughput, not polish.
- Never hand-edit pulled game code. The sim is loaded as the site ships it.
- Use CodeGraph (`codegraph_explore` with projectPath, or `codegraph explore "<query>"` in a shell) before grep/Read to find code, ours and the game's. `codegraph.json` forces the gitignored `game/current/*.js` into the index (vendor/prev/diff excluded). Index in `.codegraph/` (gitignored); `game.py pull` runs `codegraph sync` after a game update, `codegraph index` rebuilds.

## Why Node and not a Rust port

The game is ~115 plain unminified scripts on `globalThis.SQ`; 53 of them (physics, swings, sim, match, CPU opponent, referee...) have no browser globals and load as-is in Node `vm`. Measured: ~7.8k sim steps/s per core for CPU vs CPU (32x realtime at 240 Hz), ~16-17k ticks/s per worker process with the agent (~70x realtime). Profile: physics.js `fly`/`step` 34%, courtcraft.js (CPU planner) 16%, sim.js 15%. With the speedups below the agent worker does ~1.7x that. A Rust port would be 30k+ lines of physics, swing, referee and opponent logic that would drift from the live game on every update (it changes often); the sim already outruns what PPO on one GPU consumes. Not worth it.

## Speedups

- `planAhead` is skipped (`SQ.Sim.prototype.planAhead` no-op in worker.mjs, `SQ_AHEAD=1` turns it back on). It runs the lob/serve floor solver ahead of the strike only to fill the `shots.js` `AHEAD` cache so the strike frame doesn't stutter in a browser; the strike computes the same answers anyway. It was 46% of worker time. `uv run check_sim.py` plays seeded matches both ways and checks the obs are bit-identical (also ~1.7x faster). Run it after every game update; if it says `DIFFERS`, remove the no-op until understood.
- PPO update runs in a background thread (like ../zero-k-ai) while the next rollout plays, with a separate `actor` copy of the net for the rollout, synced after each update. So the rollout policy is one update behind the learner (PPO's ratio uses the actor's logprobs, so this is just slightly off-policy). Snapshots and checkpoint saves happen between updates, never during one.
- No rendering, no browser scripts: the sim is a fixed 240 Hz step loop with nothing else. JSON over pipes is <1% of worker time, not worth shared memory.
- Not done: CUDA graphs for inference (zero-k has them). The net is a small MLP + LSTMCell and the run is sim-bound, so not worth it until the GPU shows up as the bottleneck.

## Layout

- `game.py pull`: downloads index.html + every `<script src>` in page order into `game/current` (old one to `game/prev`), `build` writes `game/current/sim.json` (scripts with no browser globals, in order), `diff` writes per-file unified diffs to `game/diff` and `game/diff.md` (`SIM` marks files the sim loads).
- `sim/game.mjs`: `load()` runs the `sim.json` scripts in Node (stubs `window`, `localStorage`), checks the SQ pieces exist, parses the shot keys from `ui.js` `KEYS.codes`. `rules()` = ranked settings (`SQ.STANDARD` + `SQ.UNAIDED`) with every assist off.
- `sim/worker.mjs`: N matches per Node process, JSON lines on stdin/stdout (obs as base64 float32, 2 rows per match: seat 0 and seat 1). Each match has a mode: `CPU` (seat 1 is `SQ.Opponent`, a graded opponent or a named rival, `--grade`, `--span`, `--rivals`; its obs row is zeros) or `POLICY` (seat 1 is keys too, driven by Python: self-play or a snapshot). Python sends the mode of each match's next match with every step (`next`). One sim tick is exactly one frame step of main.js (`sim.update(1/240, input)`); key presses go through the same calls main.js makes (`sim.shot`, `sim.release`, `sim.holdPress`, `sim.stretchKey`, `sim.bounceBall`, `match.appeal`) and `input` is built like `readInput` (arrows held before a shot key within 130 ms aim it, others run).
- `sim/agent.mjs`: the agent side shared by the trainer and the browser: human model, keys, `Seat` (fingers, key presses through the game's own calls, `observe`), obs names, `HEADS`. `worker.mjs` imports it; `watch.py` injects it into the live page, so the browser bot sees and presses exactly as in training.
- `common.py`: `Workers`, `Net` (obs norm -> MLP -> LSTMCell -> heads + value). Heads: run x (3), run z (3), shot key (none + one per `ui.js` shot key), Shift, Space, F (let), when (0/2/4/6/8/10 extra ticks before this decision's shot key change lands). Obs/action migration (below).
- `train.py`: recurrent PPO over all seats, a `learn` mask per seat and step. Matches: `--cpu-share` vs the game CPU, `--snap-share` vs a frozen snapshot (PFSP on win rate, recent-5 half the time; the snapshot has its own LSTM state), the rest self-play where both seats learn. Snapshot every `--snap-every` its into `pool.pt` (names/heads kept per entry). CPU grade starts at `--grade` and goes up `--step` when the win rate over the last 200 CPU matches reaches `--promote` (grade saved in the checkpoint). `eval.py`: vs CPU or `--vs other.pt`; win rate, keys/s, stroke timing labels, reaction latency, win by ping band.
- `watch.py`: watch the policy play the game's CPU in a real browser on solosquash.com (Playwright, profile in `runs/browser`). Injects `agent.mjs` + `sim/watch_hook.js` after the page loads: the hook wraps `sim.update` and, only in an offline single player `SQ.Match` (never online, never watching), feeds player 0's input from a `Seat` instead of your keys, with the training rules layered over your settings (manual swing, no footwork/auto-lunge/markers, every assist off). The net runs in JS in the page (MLP + LSTMCell, checked equal to torch to 2e-7). `--remote user@host:path/runs/main/policy.pt` pulls the training PC's policy over SSH every `--poll` s (paramiko, asks for the password once) and hot-reloads it; the LSTM state resets at the next match. Train writes `runs/main/policy.pt` (weights only) every `--export-every` its. Intervals and stuck decisions are cleared like the worker's referee. No ping simulation in watch (ping obs 0, offline).
- `start.ps1` / `stop.ps1`: background training (resumes `runs/main/ckpt.pt`), log `runs/main/train.log`.

## No automatic timing

The game can time strokes for you. All of it is off, so the bot must time every swing by when it lets go of the shot key:
- `swing: 'manual'` (not `'assisted'`): a stroke starts on key release (`startManual`); no stroke is played for you when the ball arrives, no shadow swing.
- A serve key let go in the first half of the toss is a "tap" that the game times for you (`release`, `a.safe`). The worker never lets a shot key up before half the toss is gone (`releaseOk`).
- `footwork: 'off'`, `autoT: false`, `autoDive: false`, and `autoLunge: false` unless `--auto-lunge` (ranked allows Auto-lunge; it also auto-waits the racket for the lunge, `arm.wait`).
- Markers off (`timing`, `landing`, `stand`, `letCue`); the obs never contains the game's predicted contact point (`sim.pred`, `p.spot`, `p.ideal`).

## Starter guidance (imitation of the assists)

The sim always plays manual, but early on the policy is also taught what the assists would have done. `teach()` in worker.mjs labels each seat every decision from the true state: move_x/move_z toward `p.spot` (footwork 'full') while the ball is yours, toward `match.clearSpot` (autoT) after you played; shot = some key held once a contact is under 0.8 s away, let go at the sweet spot (`p.ideal.t`, what `timingError` judges against; `findContact` was ~33 ms early) - swing lead - the seat's motor delay, on the last decision before that moment with `when` = the wait that lands it on time; serves the same off `hold.tc`; Shift/Space up; F down while the game's let cue would show in a rally (`m.watch.stillThere` + `canAppeal`), or after a lost point only if `watch.worst` had a level 2 case (the cue shows on every lost point; that taught asking on all of them); no live ball (between points, referee, interval): stand still, no keys. Feet labels have hysteresis (go 0.3 m, stop 0.1 m) so they don't flicker. Which shot is never labelled. train.py adds `--bc` (default 1) x cross-entropy to those labels (`Net.imitate`), fading linearly as the CPU grade climbs `--bc-fade` (default 2.0) above `meta.bc_from`, down to a floor `--bc-min` (default 0.1), never 0: with no floor, entropy climbed and win rate fell once it hit 0 at grade 0 (with `--ent` 0.01; now 0.003). Log: `bc <loss>x<weight>`. The teacher played straight: 24 hits/match, 226-14 points, 56% perfect timing vs grade -1.75..-1 (random: 2 hits). Measured 2026-12: on the 50 ms decision grid alone the teacher got 29% Perfect (the policy plateaued at 27%, grade 1.25, win ~40%); with `when` 50%; aimed at `p.ideal` 82% (err -5+-38 ms). Labels use information the policy doesn't see (true positions, the game's prediction); that is fine for a teacher, the policy only ever acts from its own obs. `--bc 0` turns it off. The timing part (shot key down/up + `when`) is weighted `max(bc weight, --bc-timing)` (default 0.5), so it never fades to the 0.1 floor. Log: `time <loss>x<weight>`.

Reviews: `Seat.wantsReview` (agent.mjs) asks for a review of a decision when the expected swing from the "of 10 referees" split (what the decision card shows) beats the chance of losing the review, as the game resolves them (`lookAgain`: upheld, overruled to the truth, or inconclusive half the time when the split backs the call at least as much). A kept review is worth 0.3 of a point, 0.6 if it is the last, 0 at game ball. Sent after the seat's sight + finger delay + 0.5-2.2 s to think (inside the review window). Not a policy action.

## Rewards (worker.mjs `RW`)

Point +1 won / -1.5 lost, match +2 / -3 (`lose` 1.5x: not losing matters more than winning), -0.01 per second of live rally for both seats (finish points, don't drag the match out), strike +0.05, timing +0.04 for a stroke let go in the Perfect window (`e.timing`), down to -0.02 at 0.1 s outside it, key change -0.0005, holding a serve over 4 s -0.002/tick. For looks: `still` -0.04 per second an arrow is held with no live ball (stand after a point, don't wander); `flip` -0.0015 per direction change of a move head (`Seat.setWant`), x3 for a turn straight round. Lets: +0.2 for a let or stroke given on your own appeal, -0.3 for a no let. After a point `Seat.cheer` sometimes makes a gesture (won: half the time, fist/thumb/wave/dust; lost: 15%, clap/thumb/shrug) through `SQ.Between.ask`, the same call as the 1-5 keys, after sight + finger delay; not a policy action. Log: `turns/s`, `idle-walk` (share of time walking with no live ball), `lets rally g/a dead g/a` (appeals in a rally vs after the ball died), `err` mean+-sd of stroke timing error in ms (serves excluded).

## Self-play plumbing

The sim treats player 0 as "you" and player 1 as the CPU. For a `POLICY` match the worker, per instance, without touching game code: sets `players[1].ai = null`; wraps `sim.updatePlayer` so player 1 reads its own `input` (the game passes one `input` to both); wraps `match.setupServe` to lend player 1 a stub ai (`serveHabit`, `rememberServe`, `serveDelay`) for that call, because it assumes one; and for player 1's key releases swaps `sim.players` for the call, because `Sim.release` is hard-wired to `players[0]` (everything under it indexes players by id). Other key calls take a player index. Squash shares one court facing the front wall, so seats need no mirroring. Checked: 143 random-vs-random matches, points 1013 vs 996.

## Ping

Each match draws a ping (`--ping` 10-200 ms round trip, ranked calls a match off over 200; `--offline` share with 0), same for both seats, and it is in the obs (`ping` = ms / 200) so the policy knows it. Live, read it from the game (`SQ.Net` instance `.ping`). Simulated as online play shows it (net.js): your own player and your own ball are local, so no extra delay; the opponent's position is extrapolated from their last update (`drive`, so ~30% of one-way extra lag here) and their swing pose arrives one way late (`pose`); after their strike the ball waits at their strings until word of it comes (`steps`, `HOLD`), then hurries to catch up, so the ball is one way late from their strike and that lag shrinks to 0 over about half a one-way more. All on top of the human `see` delay.

## Adding or removing obs and actions

Every obs value has a name (`add('ball.x', ...)` in `Seat.observe`) and every action head option has a name (`HEADS` in worker.mjs; shot options are `code:shot:aim` straight from `ui.js`, so a new shot key in the game appears by itself). Checkpoints and pool entries store `names` and `heads`. On `--resume` (and in eval), when they differ from the worker: `common.migrate` remaps the first Linear's columns and the Norm stats by obs name (new obs: zero weight, mean 0 var 1, so the policy's output is unchanged), remaps the policy head's rows by (head, option) (new options: zero weight and the default bias, -2 for button/shot options), keeps everything else, resets the optimizer state, and prints `MIGRATED checkpoint: ...` with what was added and removed. Pool snapshots are migrated the same way. Just edit `observe`/`HEADS`/`setWant` and resume. A new head (not just new options) works the same way; changing `hidden` can't be migrated.

## Human model (sim/worker.mjs `human()`)

Sampled per match, so every match is a slightly different person:
- Sight: the obs is what was on screen `see` = 32-46 ticks (133-192 ms) ago, +-1.5-3.5 ticks jitter per decision. Ball and opponent positions get noise; velocities are differences over 50 ms of what was seen. Only positions, swing phase and a few flags: no ball spin, no predicted path. Also `me.motor`/`me.see` (your own lag, known from practice) and `me.lastTiming` (your last stroke's timing error, once seen: the game shows Early/Perfect/Late).
- Fingers: the policy picks the wanted key set every `--skip` 12 ticks (50 ms), plus `when` ticks of extra wait for shot keys (a person lets go when they mean to, not on a 50 ms grid; Perfect is +-35 ms). Each change lands after `motor` 10-22 ticks (42-92 ms) + jitter, a held key stays down at least `hold` ticks (58-92 ms), a released key can't be re-pressed for `repress` ticks, all changes share a token bucket (7-11 per second, burst 4). Each key change costs `RW.key`.
- Variability: actions are sampled from the policy (never greedy in play), plus the per-match human parameters.
- Visible-cue reaction is ~180-330 ms. `react` in the log/eval = first move key after an opponent stroke, counting only moves decided after the stroke; below ~180 ms is a guess, not a reaction.

## Updating (game patch)

1. `uv run game.py pull` (pulls, rebuilds sim.json, diffs). Read `game/diff.md`, especially `SIM` files and `ui.js` key changes.
2. Smoke: `uv run train.py --minutes 2 --workers 4 --out runs/smoke`. `game load: missing ...` names what broke. Then `uv run check_sim.py` (planAhead skip still exact).
3. A changed obs or action layout migrates by name on `--resume` (see above); check the `MIGRATED` line.
4. `.\stop.ps1`, `.\start.ps1`.
