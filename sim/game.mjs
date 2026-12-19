import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const GAME = path.resolve(import.meta.dirname, '..', 'game', 'current');

export function load() {
  const list = JSON.parse(fs.readFileSync(path.join(GAME, 'sim.json'), 'utf8'));
  globalThis.window = globalThis;
  globalThis.SQ = {};
  const store = {};
  globalThis.localStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); }, removeItem: (k) => { delete store[k]; } };
  const failed = [];
  for (const f of list) {
    try { vm.runInThisContext(fs.readFileSync(path.join(GAME, f), 'utf8'), { filename: f }); }
    catch (e) { failed.push(f + ': ' + String(e.message).split('\n')[0]); }
  }
  const SQ = globalThis.SQ;
  const need = ['Sim', 'Match', 'Opponent', 'Physics', 'Swings', 'STANDARD', 'UNAIDED', 'defaultSettings'];
  const missing = need.filter((k) => !SQ[k]);
  if (missing.length) throw new Error('game load: missing SQ.' + missing.join(', SQ.') + (failed.length ? ' | failed scripts: ' + failed.join(' ; ') : ''));
  const ui = fs.readFileSync(path.join(GAME, 'ui.js'), 'utf8');
  const block = /codes:\s*\{([^}]*)\}/.exec(ui);
  if (!block) throw new Error('game load: shot key table (KEYS.codes) not found in ui.js');
  const shots = [...block[1].matchAll(/(Key\w+):\s*\['(\w+)',\s*'(\w+)'\]/g)].map((m) => ({ code: m[1], shot: m[2], aim: m[3] }));
  if (shots.length < 6) throw new Error('game load: only ' + shots.length + ' shot keys parsed from ui.js');
  return { SQ, shots, failed };
}

export function rules(SQ, autoLunge) {
  return Object.assign(SQ.defaultSettings(), SQ.STANDARD, SQ.UNAIDED, {
    swing: 'manual', footwork: 'off', autoT: false, autoDive: false, autoLunge: !!autoLunge,
    warmup: false, between: 'quick', highlights: false, letCue: false, timing: false, landing: false, stand: false,
  });
}
