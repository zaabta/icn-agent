import test from 'node:test';
import assert from 'node:assert/strict';
import { renderCappedComparison, renderCompleteRows, renderVerifiedScalar } from '../src/agent/semantic/result-renderer.js';
const fixture = () => {
  const rows = Array.from({length: 40}, (_, i) => ({ name: `D${i}`, hours: '225' }));
  return { raw: { rows, rowCount: 40, columns: [{name:'name'}, {name:'hours'}], resultScope:'all_matching', limitReached:false },
    protectedResult: { rows }, fields: ['name','hours'], authorized:true, restore: (v: unknown) => v };
};
test('renders all 40 rows including ties', () => assert.equal(renderCompleteRows(fixture())?.split('\n').length, 42));
test('rejects incomplete or unauthorized results', () => {
  const f = fixture(); assert.equal(renderCompleteRows({...f, authorized:false}), undefined);
  f.raw.rowCount = 41; assert.equal(renderCompleteRows(f), undefined);
});
test('renders protected data only and respects redaction', () => {
  const f = fixture(); f.protectedResult = {rows: f.raw.rows.map(r => ({...r, hours:'[REDACTED]'}))};
  const answer = renderCompleteRows(f)!; assert.match(answer, /REDACTED/); assert.doesNotMatch(answer, /225/);
});
test('rejects unknown fields and unresolved references', () => {
  const f = fixture(); assert.equal(renderCompleteRows({...f, fields:['unknown']}), undefined);
  assert.equal(renderCompleteRows({...f, restore: () => 'ICNCELL_T1_1_1_END'}), undefined);
});

test('verified scalar preserves aggregate rather than row count', () => {
  const rows = [{ total_hours: '740725.25' }];
  const input = { raw: { rows, rowCount: 1, columns: [{name:'total_hours',type:'number',classification:'AGGREGATE'}], resultScope:'all_matching',limitReached:false }, protectedResult:{rows}, fields:[], authorized:true, restore:(v:unknown)=>v };
  assert.match(renderVerifiedScalar(input)!, /740725\.25/);
  assert.equal(renderVerifiedScalar({...input,restore:()=> '1'}),undefined);
  assert.equal(renderVerifiedScalar({...input,authorized:false}),undefined);
  assert.equal(renderVerifiedScalar({...input,restore:()=> '[REDACTED]'}),undefined);
});

test('renders readable semantic headers without changing result fields', () => {
  const rows = [{ personnel_ref: 'Test Person', measure_value: '99.99', semantic_rank: 1, dimension_1_department: 'Planning' }];
  const fields = Object.keys(rows[0]!);
  const answer = renderCompleteRows({
    raw: { rows, rowCount: 1, columns: fields.map(name => ({name, type: name === 'measure_value' ? 'number' : 'string'})),
      resultScope: 'all_matching', limitReached: false, semanticMeasureColumn: 'public.fm_monthly_records.total_fm_hours' },
    protectedResult: { rows }, fields, authorized: true, restore: v => v, presentation: {locale: 'tr'},
  });
  assert.match(answer!, /^\| Personel Adı \| Toplam Fazla Mesai \(Saat\) \| Sıra \| Departman \|/);
  assert.match(answer!, /99,99/);
  assert.deepEqual(Object.keys(rows[0]!), fields);
});

test('capped detail cannot claim completeness, expose raw cells or override failed checks', () => {
  const f = fixture();
  const raw = { ...f.raw, limitReached:true, recordOutputs:{hours:'public.example.total_manhour'},
    sqlReview:{decision:'accept'},execution:{status:'completed'},provenance:{limitReached:true,appliedLimit:40} };
  const input = { ...f, raw, protectedResult:{rows:f.raw.rows.map(()=>({name:'[REDACTED]',hours:'10'}))} };
  assert.equal(renderCompleteRows(input),undefined);
  const answer = renderCappedComparison(input);
  assert.ok(answer?.includes('More records may exist'));
  assert.doesNotMatch(answer!, /D39|225/);
  assert.equal(renderCappedComparison({...input,authorized:false}),undefined);
  assert.equal(renderCappedComparison({...input,protectedResult:{rows:[]}}),undefined);
  assert.equal(renderCappedComparison({...input,restore:()=> '⟦VALUE:STRING:unknown⟧'}),undefined);
  for (const change of [{resultScope:'requested_top_n'}, {sqlReview:{decision:'reject'}},
    {provenance:{appliedLimit:100,limitReached:true}}, {contextTruncated:true}, {execution:{status:'failed'}}])
    assert.equal(renderCappedComparison({...input,raw:{...raw,...change}}),undefined);
});
