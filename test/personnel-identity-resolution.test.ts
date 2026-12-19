import test from 'node:test';
import assert from 'node:assert/strict';
import { PersonnelTurns, personnelFM, personnelMessageMarker, isPersonnelMessage, pendingPersonnelMessage } from '../src/agent/semantic/personnel-fm.js';

const employee = { id:'private-key', name:'Okan Serbest' };
const parse = (message:string) => new PersonnelTurns().take('a',message)!;
function fixture(...responses: unknown[][]) {
  const calls: {sql:string; values:unknown[]}[] = [];
  return { calls, async $queryRaw<T>(query:TemplateStringsArray,...values:unknown[]) {
    calls.push({ sql:query.join('?'),values });
    assert.ok(responses.length);
    return responses.shift() as T;
  }};
}
test('typo, year alone, confirmation, bound key and decimal hours', async()=>{
  const turns = new PersonnelTurns();
  const db = fixture([employee],[employee],[{month:11,hours:'12.50',total:'12.50'}]);
  const first = await personnelFM(db,turns.take('a',"Okan Serberst'in fazla mesaisi var mı?")!);
  assert.equal(first.outcome,'clarification');
  turns.remember('a',first.next);
  assert.equal(turns.take('b','2026'),undefined);
  const second = await personnelFM(db,turns.take('a','2026, ayını bilmiyorum.')!);
  assert.match(second.answer,/Okan Serbest/);
  assert.equal(db.calls.length,1);
  turns.remember('a',second.next);
  const result = await personnelFM(db,turns.take('a','evet')!);
  assert.match(result.answer,/12.50 saat/);
  assert.doesNotMatch(result.answer,/private-key/);
  assert.deepEqual(db.calls[2]!.values,['private-key',2026,null,null]);
  assert.ok(db.calls.every(c=>!c.sql.includes('private-key')));
});
test('duplicate names never select a person',async()=>{
  const db = fixture([employee,{...employee,id:'other'}]);
  assert.equal((await personnelFM(db,parse('OKAN SERBEST fazle mesai nedir 2026?'))).outcome,'empty');
  assert.equal(db.calls.length,1);
});
test('month, zero and absent rows differ',async()=>{
  const intent = parse('Kasım 2026 Okan Serbest fazla mesai kaç saat?');
  assert.equal(intent.month,11);
  assert.equal((await personnelFM(fixture([employee],[]),intent)).outcome,'empty');
  assert.equal((await personnelFM(fixture([employee],[{month:11,hours:'0',total:'0'}]),intent)).outcome,'success');
});
test('rank by aggregate, preserve ties', async()=>{
  const db = fixture([{name:'Test User', hours:'72'}]);
  const result = await personnelFM(db,parse('2026 en fazla mesai yapan kimdir?'));
  assert.match(result.answer,/72 saat/);
  assert.match(db.calls[0]!.sql,/WITH TIES/);
});
test('department and global analytics stay on graph',()=>{
  for (const s of ['Kasım 2026 toplam fazla mesai kaç saat?', 'Departman bazlı fazla mesai', 'Daily Reports fazla mesai']) assert.equal(parse(s),undefined);
});
test('rejected spelling does not fetch hours',async()=>{
  const turns = new PersonnelTurns();
  const db = fixture([employee]);
  const suggestion = await personnelFM(db,parse('2026 Okan Serberst fazla mesai var mı?'));
  turns.remember('a',suggestion.next);
  assert.equal((await personnelFM(db,turns.take('a','hayır')!)).outcome,'empty');
  assert.equal(db.calls.length,1);
});
test('multiple periods and overlarge rankings cannot silently change scope',async()=>{
  for (const query of ['Kasım Aralık 2026 Okan Serbest fazla mesai', '2026 en çok mesai yapan 101 kişi'])
    assert.equal((await personnelFM(fixture(),parse(query))).outcome,'empty');
});

test('persisted clarification survives a fresh turn resolver', async()=>{
  const first = await personnelFM(fixture(),parse('Okan Serberst fazla mesai var mı?'));
  const marker = JSON.parse(JSON.stringify(personnelMessageMarker(first.next)));
  const fresh = new PersonnelTurns();
  fresh.remember('a',pendingPersonnelMessage(marker));
  const intent = fresh.take('a','2026, ayını bilmiyorum.');
  assert.equal(intent?.name,'okan serberst');
  assert.equal(intent?.year,2026);
  assert.equal(intent?.month,undefined);
  assert.equal(isPersonnelMessage(marker),true);
  assert.equal(isPersonnelMessage({}),false);
  assert.equal(pendingPersonnelMessage({...marker,expiresAt:0}),undefined);
});

test('reported ranking variants use local identity path', async()=>{
  for (const [query,top,direction,month] of [
    ['- Kasım 2026 en fazla mesai yapan kimdir?',1,'desc',11],
    ['- 2026 yılında en fazla mesai yapan 10 kişi kimdir?\nadı ve soyadı',10,'desc',undefined],
    ['2026 yılında en az fazla mesai yapan kimdir?',1,'asc',undefined],
  ] as const) {
    const intent = parse(query);
    assert.equal(intent.top,top); assert.equal(intent.direction,direction); assert.equal(intent.month,month);
    const db = fixture([{name:'Test User',hours:'12.5'}]);
    assert.match((await personnelFM(db,intent)).answer,/Test User/);
    assert.deepEqual(db.calls[0]!.values.slice(-4),[direction==='asc',direction==='desc',top!==1,top]);
  }
});
test('ranking accepts implicit personnel noun and preserves explicit limits and lowest-positive semantics', async()=>{
  for (const [query, top, direction, month, withTies] of [
    ['Kasım 2026 en fazla mesai yapan personel kim?', 1, 'desc', 11, true],
    ['2026 yılında en fazla mesai yapan personel kimdir?', 1, 'desc', undefined, true],
    ['Kasım 2026 en fazla mesai yapan 5 personeli göster', 5, 'desc', 11, false],
    ['Kasım 2026 en az mesai yapan personel kim?', 1, 'asc', 11, true],
  ] as const) {
    const intent = parse(query);
    assert.equal(intent.top, top);
    assert.equal(intent.direction, direction);
    assert.equal(intent.month, month);
    assert.equal(intent.withTies, withTies);
    const db = fixture([{ name: 'Test User', hours: '12.5' }]);
    assert.equal((await personnelFM(db, intent)).outcome, 'success');
    assert.match(db.calls[0]!.sql, /HAVING SUM\(total_fm_hours\)>0/);
    assert.deepEqual(db.calls[0]!.values.slice(-4), [direction === 'asc', direction === 'desc', !withTies, top]);
  }
});
test('month between possessive name and measure preserves name',()=>{
  const intent = parse("- Okan Serbest'in Ekim 2026 fazla mesaisi kaç saat?");
  assert.equal(intent.name,'okan serbest'); assert.equal(intent.month,10);
});


test('dynamic ranking limits and accusative forms stay local', async()=>{
  for (const n of [1,10,20,40,50,100]) {
    const intent = parse(`2026 yılında en fazla mesai yapan ${n} personeli göster.`);
    assert.equal(intent.top,n);
    assert.equal(intent.invalid,false);
    const db = fixture(Array.from({length:n},(_,i)=>({name:`Test ${String.fromCharCode(65+Math.floor(i/26))}${String.fromCharCode(65+i%26)}`,hours:'12.5'})));
    const result = await personnelFM(db,intent);
    assert.equal(result.outcome,'success');
    assert.equal(db.calls[0]!.values.at(-1),n);
    assert.equal(result.answer.split('\n').length,n+1);
  }
  const db = fixture();
  assert.equal((await personnelFM(db,parse('2026 en fazla mesai yapan 101 personeli göster'))).outcome,'empty');
  assert.equal(db.calls.length,0);
});
test('ranking followup retains period and direction through persisted marker',async()=>{
  const result = await personnelFM(fixture([{name:'Test User',hours:'2'}]),parse('Kasım 2026 en az fazla mesai yapan kimdir?'));
  const turns = new PersonnelTurns();
  turns.remember('a',pendingPersonnelMessage(personnelMessageMarker(result.next)));
  assert.equal(turns.take('b','İlk 40 kişiyi göster'),undefined);
  const intent = turns.take('a','İlk 40 kişiyi göster')!;
  assert.equal(intent.top,40); assert.equal(intent.month,11); assert.equal(intent.year,2026); assert.equal(intent.direction,'asc');
});

 test('explicit ranking uses stable unique secondary key, implicit winner preserves ties',async()=>{
  for (const [query,exact] of [['2026 en fazla mesai yapan 100 personeli göster',true],['2026 en fazla mesai yapan kimdir?',false]] as const) {
    const db=fixture([{name:'Test User',hours:'2'}]);
    await personnelFM(db,parse(query));
    assert.match(db.calls[0]!.sql,/CASE WHEN \?::boolean THEN t.personnel_id END ASC/);
    assert.equal(db.calls[0]!.values.at(-2),exact);
  }
  const turns=new PersonnelTurns();
  turns.remember('a',parse('2026 en fazla mesai yapan kimdir?'));
  assert.equal(turns.take('a','İlk 100 kişiyi göster')?.withTies,false);
});

test('annual individual total wording stays local',()=>{
  const intent = parse("Okan Serbest'in 2026 yılında toplam fazla mesaisi kaç saat?");
  assert.equal(intent?.name,'okan serbest');
  assert.equal(intent?.year,2026);
  assert.equal(intent?.invalid,false);
});

test('short individual request retains identity across period clarification and successful followup', async()=>{
  const turns = new PersonnelTurns();
  const first = await personnelFM(fixture(),turns.take('a','Test User fazla mesaisi kaç?')!);
  assert.equal(first.outcome,'clarification');
  assert.equal(first.next?.name,'test user');
  const fresh = new PersonnelTurns();
  fresh.remember('a',pendingPersonnelMessage(personnelMessageMarker(first.next)));
  const intent = fresh.take('a','kısım 2026')!;
  assert.equal(intent.month,11); assert.equal(intent.year,2026);
  const result = await personnelFM(fixture([{id:'private-key',name:'Test User'}],[{month:11,hours:'12.5',total:'12.5'}]),intent);
  assert.equal(result.outcome,'success');
  fresh.remember('a',pendingPersonnelMessage(personnelMessageMarker(result.next)));
  const next = fresh.take('a','Peki Ekim ayında?')!;
  assert.equal(next.name,'test user'); assert.equal(next.year,2026); assert.equal(next.month,10);
});
test('quoted name and informal question remain local without inheriting another identity',()=>{
  const turns = new PersonnelTurns();
  turns.remember('a',parse('2026 Okan Serbest fazla mesai kaç saat?'));
  const intent = turns.take('a','"Test User" onun fazla mesai ne dir ?')!;
  assert.equal(intent.name,'test user'); assert.equal(intent.year,undefined);
  assert.equal(parse('2026 Test User fazla mesai departman bazında'),undefined);
});
