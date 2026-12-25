import assert from 'node:assert/strict';
import test from 'node:test';
import { PGlite } from '@electric-sql/pglite';
import { ATOMIC_SQL_SCHEMA as schema } from '../src/agent/semantic/atomic-sql-business-context.js';
import { compileSemanticQueryPlan, semanticQueryPlanSchema } from '../src/agent/semantic/semantic-query-plan.js';
import { getApprovedSqlRelationships, validateAtomicSql } from '../src/agent/semantic/sql-query-validator.js';

const source = 'public.fm_monthly_records';
const left = source+'.total_fm_hours', right = source+'.fm_limit_hours';
const key = source+'.personnel_id', department = source+'.department_name';
const comparison = {stage:'record', left, right, operator:'>', output:'filter'};
const relationships = getApprovedSqlRelationships();
const compile = (extra: object = {}) => compileSemanticQueryPlan(semanticQueryPlanSchema.parse({
  source, dimensions: [], measure: {operation:'count', column:null}, filters: [], top:null,
  fieldComparison: comparison, ...extra,
}), schema, relationships, 100);

test('rejects different units, protected fields, unrelated populations and unvalidated expressions', () => {
  for (const change of [{right:source+'.attendance_days'}, {right:key}, {right:'report_assistant.reports.manhour'},
    {right:source+'.needs_review'}, {stage:'aggregate'}, {operator:'> OR TRUE'}, {left:'sum('+left+')'}, {right:left}])
    assert.throws(()=>compile({fieldComparison:{...comparison,...change}}));
  assert.throws(()=>compile({fieldComparison:{...comparison,output:'records'},measure:{operation:'lookup_record',column:left}}));
});

test('record comparisons retain nullable differences, count once per entity and group, distinguish zero from missing', async () => {
  const db = new PGlite();
  try {
    await db.exec(`create table fm_monthly_records(personnel_id uuid, department_name text,total_fm_hours numeric,fm_limit_hours numeric,excess_fm_hours numeric);
      insert into fm_monthly_records values
      ('00000000-0000-4000-8000-000000000001','A',8,10,0),
      ('00000000-0000-4000-8000-000000000002','A',10,10,0),
      ('00000000-0000-4000-8000-000000000003','B',12,10,2),
      ('00000000-0000-4000-8000-000000000003','B',13,11,2),
      ('00000000-0000-4000-8000-000000000004','C',12,null,0),
      ('00000000-0000-4000-8000-000000000005','D',null,1,0)`);
    const run = async (extra: object) => {
      const query = compile(extra);
      const checked = await validateAtomicSql(query.sql,query.parameters,schema,relationships);
      return (await db.query<Record<string,unknown>>(checked.sql,checked.parameters)).rows.map(row=>Object.values(row));
    };
    assert.deepEqual(await run({}),[[2]]);
    assert.deepEqual(await run({cohort:{key}}),[[1]]);
    assert.deepEqual(await run({cohort:{key},fieldComparison:undefined,
      filters:[{column:source+'.excess_fm_hours',operator:'>',value:'0'}]}),[[1]]);
    assert.deepEqual(await run({cohort:{key},dimensions:[department]}),[['A',0],['B',1]]);
    for(const value of ['C','D','missing'])
      assert.deepEqual(await run({filters:[{column:department,operator:'=',value}]}),[]);
    for(const operator of ['=','<']) assert.deepEqual(await run({fieldComparison:{...comparison,operator}}),[[1]]);
    const records = { ...comparison,output:'records',operator:null };
    for(const column of [null,source+'.excess_fm_hours']) {
      const rows=await run({fieldComparison:records,measure:{operation:'lookup_record',column}});
      assert.deepEqual(rows.map(r=>r[2]),[column?'0':'-2','0','2','2',null,null]);
    }
    const rank = {fieldComparison:{...records, operator:'>'},measure:{operation:'lookup_record',column:null},top:1};
    assert.deepEqual(await run(rank),[['12','10','2']]);
    assert.deepEqual(await run({fieldComparison:{...comparison,output:'difference'},measure:{operation:'sum',column:left},dimensions:[department],top:1}),[['B','4']]);
  } finally {await db.close();}
});

test('record ranking keeps both operands and requires the existing identity grant', async () => {
  const plan = semanticQueryPlanSchema.parse({
    source, dimensions: [], top: 10, filters: [], identity: { column:key, reference:null, include:true },
    measure:{operation:'lookup_record', column:source+'.excess_fm_hours'},
    fieldComparison:{...comparison, output:'records'},
  });
  assert.throws(()=>compileSemanticQueryPlan(plan,schema,relationships,100));
  const compiled = compileSemanticQueryPlan(plan,schema,relationships,100,{authorized:true,references:new Map()});
  await assert.rejects(validateAtomicSql(compiled.sql,compiled.parameters,schema,relationships));
  const validated = await validateAtomicSql(compiled.sql,compiled.parameters,schema,relationships,
    {column:key,outputAlias:'personnel_ref',include:true,ids:[]});
  assert.deepEqual(validated.columns.map(c=>c.name),['left_value','right_value','personnel_ref','measure_value','semantic_rank']);
});

test('same-unit comparison on another approved source requires no identity or cohort', async () => {
  const source = 'report_assistant.reports';
  const plan = semanticQueryPlanSchema.parse({
    source, dimensions:[source+'.company'], top:null, filters:[], measure:{operation:'count',column:null},
    fieldComparison:{...comparison,left:source+'.total_manhour',right:source+'.manhour'},
  });
  const compiled = compileSemanticQueryPlan(plan,schema,relationships,100);
  const validated = await validateAtomicSql(compiled.sql,compiled.parameters,schema,relationships);
  assert.deepEqual(validated.columns.map(c=>c.name),['dimension_1_company','row_count']);
});

test('review separates the match condition from the eligible population', () => {
  const { operation, sql } = compile({ cohort: {key}, fieldComparison:undefined, filters:[
    { column:source+'.month', operator:'=', value:'11' },
    { column:source+'.excess_fm_hours', operator:'>', value:'0' },
  ] });
  assert.ok('matchFilter' in operation);
  assert.deepEqual(operation.filters,[{column:source+'.month',operator:'=',parameter:'$1'}]);
  assert.deepEqual(operation.matchFilter,{column:source+'.excess_fm_hours',operator:'>',parameter:'$2'});
  assert.match(sql,/CASE WHEN s0\."excess_fm_hours" > \$2/);
  assert.doesNotMatch(sql,/WHERE .*"excess_fm_hours" > \$2/);
});
