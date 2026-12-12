import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createContext, Script } from 'node:vm'
import test from 'node:test'
import ts from 'typescript'
import { segmentedTitleControls, titleSwitchOff } from '../src/controls.ts'

// Evaluate the real handlers from main.ts without booting Tauri (same pattern as rollback.test.mjs).
const src = ts.createSourceFile('main.ts', readFileSync(new URL('../src/main.ts', import.meta.url), 'utf8'), ts.ScriptTarget.Latest)
const names = ['saveTitleSetting', 'formatChoiceLabel', 'settingValue', 'frameGenerationOptions']
const parts = src.statements.filter(node =>
  (ts.isFunctionDeclaration(node) && names.includes(node.name?.text)) ||
  (ts.isVariableStatement(node) && node.declarationList.declarations[0].name.getText(src) === 'TITLE_CASE'))
assert.equal(parts.length, names.length + 1)
const script = new Script(ts.transpileModule(parts.map(node => node.getText(src)).join('\n'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
}).outputText, { filename: 'main.ts:settings' })

function launcher(gpu, saved) {
  const state = {
    values: { ...saved }, pendingSettingWrites: {}, settingsRequest: 0, settingFlushTimer: undefined,
    definitions: new Map([
      ['frame_generation', { label: 'Frame generation' }], ['frame_generator', { label: 'Frame generator' }],
      ['hdr', { label: 'HDR' }], ['display_mode', { label: 'Display mode' }], ['texture_detail', { label: 'Texture detail' }],
    ]),
    segmentedTitleControls, titleSwitchOff, t: text => text, flashes: [],
    isNvidiaGpu: () => gpu === 'nvidia', isIntelGpu: () => gpu === 'intel', vendor: () => gpu, hardware: undefined,
    flushSettingWrites(message) { state.flashes.push(message) },
    window: { clearTimeout() {}, setTimeout() {} },
  }
  script.runInContext(createContext(state))
  return state
}

test('switching the frame generator to Auto on a non-NVIDIA card clamps 3x/4x like switching to FSR does', () => {
  // Intel Arc: XeSS frame generation supports 4x. Auto resolves to FSR there, which is 2x only.
  const app = launcher('intel', { frame_generator: 'xess', frame_generation: '4x' })
  assert.ok(!app.frameGenerationOptions().find(opt => opt.value === '4x').disabled, '4x is offered with XeSS on Arc')
  app.saveTitleSetting('frame_generator', 'default')
  const four = app.frameGenerationOptions().find(opt => opt.value === '4x')
  assert.equal(four.disabled, true, 'the launcher itself says Auto is FSR, 2x only')
  assert.equal(app.settingValue('frame_generation'), '2x', 'a multiplier the launcher disables must not stay saved and selected')
  // Control: the explicit FSR choice already clamps.
  const fsr = launcher('intel', { frame_generator: 'xess', frame_generation: '4x' })
  fsr.saveTitleSetting('frame_generator', 'fsr')
  assert.equal(fsr.settingValue('frame_generation'), '2x')
})

test('a card not identified yet keeps the saved multiplier when the generator goes to Auto', () => {
  // The hardware probe is asynchronous and can fail: do not rewrite a saved 4x on a guess.
  const app = launcher('unknown', { frame_generator: 'dlss', frame_generation: '4x' })
  app.saveTitleSetting('frame_generator', 'default')
  assert.equal(app.settingValue('frame_generation'), '4x')
})

test('the save confirmation names the option the player clicked, not "Auto"', () => {
  for (const [key, label] of [['frame_generation', 'Frame generation'], ['display_mode', 'Display mode'], ['texture_detail', 'Texture detail']]) {
    const app = launcher('nvidia', {})
    const clicked = segmentedTitleControls[key].find(opt => opt.value === 'default')
    assert.notEqual(clicked.label, 'Auto')
    app.saveTitleSetting(key, clicked.value)
    assert.deepEqual([...app.flashes], [label + ': ' + clicked.label])
  }
})

test('switching HDR off confirms Off, the label of the switch position', () => {
  const app = launcher('nvidia', { hdr: 'on' })
  app.saveTitleSetting('hdr', titleSwitchOff.hdr)
  assert.deepEqual([...app.flashes], ['HDR: Off'])
})

test('Radeon preserves explicit MVFG multipliers and clamps Auto to FSR', () => {
  for (const multiplier of ['3x', '4x']) {
    const app = launcher('amd', { frame_generator: 'default', frame_generation: multiplier })
    app.saveTitleSetting('frame_generator', 'mvfg')
    assert.equal(app.settingValue('frame_generation'), multiplier)
    assert.ok(!app.frameGenerationOptions().find(opt => opt.value === multiplier).disabled)
    app.saveTitleSetting('frame_generator', 'default')
    assert.equal(app.settingValue('frame_generation'), '2x')
    assert.equal(app.frameGenerationOptions().find(opt => opt.value === multiplier).disabled, true)
  }
})
