type Period = { year?: number; month?: number };
export type Intent = Period & { name?: string; top?: number; direction?: 'asc' | 'desc'; withTies?: boolean; confirm?: string; invalid?: boolean };
type Result = { answer: string; outcome: 'success' | 'empty' | 'clarification'; next?: Intent };
type Read = { $queryRaw<T>(query: TemplateStringsArray, ...values: unknown[]): PromiseLike<T> };
type Person = { id: string; name: string };
const MAX_RANK_ROWS = 100;
const months = 'ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik'.split(' ');
const fold = (s: string) => s.toLowerCase().replace(/ı/g,'i').normalize('NFD')
  .replace(/\p{M}/gu,'').replace(/\s+/g,' ').trim();
const empty = (answer: string): Result => ({ answer, outcome: 'empty' });
const ask = (answer: string, next: Intent): Result => ({ answer, next, outcome: 'clarification' });
const clean = (s: string) => s.replace(/[^\p{L}\p{M} '-]/gu,' ').trim().slice(0,160);
function near(a: string, b: string) {
  if (a.length > b.length) return near(b,a);
  if (b.length - a.length > 1 || a.length < 6) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  return a.slice(i + Number(a.length === b.length)) === b.slice(i+1);
}

export class PersonnelTurns {
  private pending = new Map<string,{ until: number; intent: Intent }>();
  remember(key: string, intent?: Intent) {
    this.pending.delete(key);
    if (!intent) return;
    if (this.pending.size >= 500) this.pending.delete(this.pending.keys().next().value!);
    const entry = { until: Date.now()+300000, intent };
    this.pending.set(key,entry);
    setTimeout(() => {
      if (this.pending.get(key) === entry) this.pending.delete(key);
    },300000).unref();
  }
  take(key: string, message: string): Intent | undefined {
    const previous = this.pending.get(key);
    this.pending.delete(key);
    const s = fold(message).replace(/^[\s*•-]+/,'').replace(/[?,.!]/g,' ').replace(/\s+/g,' ').trim();
    const prior = previous && previous.until > Date.now() ? previous.intent : undefined;
    if (prior?.confirm && /^(evet(?: o)?|tamam|dogru)$/.test(s)) {
      return { ...prior, name: prior.confirm, confirm: undefined };
    }
    if (prior && /^(hayir|iptal)$/.test(s)) return {};
    const followup = s.match(/^ilk (\d{1,6}) (?:kisiyi|personeli|kisi|personel)(?: goster)?$/);
    if (prior?.top && !prior.invalid && prior.year && followup)
      return { ...prior, top: Number(followup[1]), withTies: false };
    const years = s.match(/\b20\d\d\b/g) ?? [];
    const normalized = s.replace(/\b(20\d\d)['’](?:da|de|ta|te|nin|in)\b/g,'$1');
    // Correct month spelling only in a short, pending period reply.
    const periodReply = prior && /^(?:peki )?[a-z]+(?: 20\d\d)?(?: ayinda| ayi)?$/.test(normalized);
    const dateText = periodReply ? normalized.replace(/\b([a-z]+)\b/g, w => {
      if (months.includes(w) || w.length < 5) return w;
      const matches = months.filter(m => m.length === w.length && [...m].filter((c,i)=>c!==w[i]).length === 1);
      return matches.length === 1 ? matches[0]! : w;
    }) : normalized;
    const dates = dateText.split(' ').filter(w=>months.includes(w));
    const period = { year: years.length ? Number(years[0]) : undefined,
      month: dates.length ? months.indexOf(dates[0]!)+1 : undefined };
    const rest = dateText.split(' ').filter(w=>!months.includes(w) && !/^20\d\d$/.test(w)).join(' ')
      .replace(/\b(?:adi ve soyadi|ad ve soyad|isimleriyle|isimleri)\b/g,' ')
      .replace(/\b(yilinda|yili|icin|ayinda|ayi|ayini bilmiyorum|tum yil)\b/g,' ').replace(/\s+/g,' ').trim();
    const invalid = years.length>1 || dates.length>1 || /\d/.test(rest.replace(/\b\d{1,6} (kisi|personel|kisiyi|personeli)\b/,''));
    if (prior && (!rest || rest === 'peki') && (period.year || period.month)) return { ...prior,
      year:period.year ?? prior.year, month:period.month ?? (period.year && prior.year ? undefined : prior.month), invalid };
    const fm = /\b(?:fazl[ae] m[ae]sai\w*|fm\w*)\b/;
    if (!fm.test(rest) && !/^en (?:fazla|cok|az) mesai yapan/.test(rest)) return;
    const rank = rest.match(/^en (fazla|cok|az) (?:fazla )?(?:mesai|fm) yapan(?: (?:(\d{1,6}) )?(?:kisi|personel|kisiyi|personeli))?(?: kimdir| kim| kimler| kimlerdir| goster)?$/);
    if (rank) return { ...period, top:Number(rank[2] ?? 1), withTies: rank[2] === undefined, direction:rank[1] === 'az' ? 'asc' : 'desc', invalid };
    const prefix = rest.split(fm)[0]!.trim().replace(/\s+toplam$/,'').replace(/['’](?:in|un|nin|nun)$/,'').replace(/\s+onun$/,'').replace(/^["“]([^"“”]+)["”]$/,'$1').trim();
    if (!/^[\p{L}'-]+(?: [\p{L}'-]+){1,4}$/u.test(prefix) ||
        /\b(toplam|personel|personeller|yonetimi|daily|reports|departman|gore|aktif|en|saat|limit|proje|bazli|rapor|unvan|tum)\b/.test(prefix)) return;
    const tail = rest.split(fm)[1]?.trim() ?? '';
    if (!/^(?:var mi|(?:toplam )?kac(?: saat(?:tir)?)?|ne dir|nedir|ne kadar|ne kader|toplam(?:i)?|goster|yapti mi|yapmis mi|)$/.test(tail))
      return undefined;
    return { ...period, year: period.year ?? (prior?.name === prefix ? prior.year : undefined), month: period.month ?? (period.year ? undefined : prior?.name === prefix ? prior.month : undefined), name:prefix, invalid };
  }
}

export async function personnelFM(db: Read, intent: Intent): Promise<Result> {
  const { year, month, top, name } = intent;
  if (intent.invalid || (top !== undefined && (top<1 || top>MAX_RANK_ROWS)))
    return empty('Tek bir yıl ve isteğe bağlı ay belirtin. Sıralama en fazla 100 kişidir.');
  if (!name && !top) return empty('Sorgu iptal edildi.');
  if (!year) return ask('Hangi yıl? Ayı bilmiyorsanız yalnızca yılı yazabilirsiniz.',intent);
  const label = month ? year+'-'+String(month).padStart(2,'0') : String(year);
  if (intent.confirm) return ask(intent.confirm+' kişisini mi kastediyorsunuz?',intent);
  if (top) {
    const rows = await db.$queryRaw<Array<{name:string|null; hours:string}>>`
      WITH totals AS (
        SELECT personnel_id, SUM(total_fm_hours) AS hours
        FROM public.fm_monthly_records
        WHERE year = ${year} AND (${month ?? null}::int IS NULL OR month = ${month ?? null}::int)
          AND personnel_id IS NOT NULL
        GROUP BY personnel_id HAVING SUM(total_fm_hours)>0
      )
      SELECT p.first_name || ' ' || p.last_name AS name, t.hours::text AS hours
      FROM totals t LEFT JOIN public.personnel p ON p.id=t.personnel_id
      ORDER BY CASE WHEN ${intent.direction === 'asc'}::boolean THEN t.hours END ASC,
        CASE WHEN ${intent.direction !== 'asc'}::boolean THEN t.hours END DESC
      , CASE WHEN ${!intent.withTies}::boolean THEN t.personnel_id END ASC
      FETCH FIRST ${top} ROWS WITH TIES`;
    if (!rows.length) return empty(label+' için pozitif fazla mesai kaydı bulunamadı.');
    if (rows.length>MAX_RANK_ROWS || (!intent.withTies && rows.length>top) || rows.some(r=>!r.name) || new Set(rows.map(r=>fold(r.name!))).size!==rows.length)
      return empty('Eşitlik veya kişi eşleşmesi nedeniyle sıralama net değil. Dönemi daraltın veya açık bir kişi sayısı belirtin.');
    return { outcome:'success', next: intent, answer:label+' • '+(intent.direction === 'asc' ? 'En düşük pozitif' : 'En yüksek')+' kayıtlı fazla mesai (Personel Yönetimi)\n'+
      rows.map(r=>'- '+clean(r.name!)+' — '+r.hours+' saat').join('\n') };
  }
  if (!name) return empty('Ad ve soyad gerekli.');
  const people = await db.$queryRaw<Person[]>`
    SELECT id, first_name || ' ' || last_name AS name FROM public.personnel
    WHERE first_name IS NOT NULL AND last_name IS NOT NULL
      LIMIT 20001`;
  if (people.length > 20000) return empty('Personel listesi güvenli arama sınırını aşıyor.');
  const exact = people.filter(p=>fold(p.name)===fold(name));
  const candidates = exact.length ? exact : people.filter(p=>near(fold(name),fold(p.name)));
  if (!candidates.length) return empty('Personel bulunamadı. Adı ve soyadı kontrol edin.');
  if (candidates.length!==1) return empty('Birden fazla eşleşme var. Tam adı ve soyadı kontrol edin. Kişisel saatler gösterilmedi.');
  const person = candidates[0]!;
  if (!exact.length) return ask(clean(person.name)+' kişisini mi kastediyorsunuz? (Evet / Hayır)',
    { ...intent, confirm:clean(person.name) });
  const rows = await db.$queryRaw<Array<{month:number; hours:string|null; total:string|null}>>`
    SELECT month, CASE WHEN COUNT(*)=COUNT(total_fm_hours) THEN SUM(total_fm_hours)::text END AS hours,
      SUM(SUM(total_fm_hours)) OVER ()::text AS total
    FROM public.fm_monthly_records WHERE personnel_id=${person.id}::uuid AND year=${year}
      AND (${month ?? null}::int IS NULL OR month=${month ?? null}::int)
    GROUP BY month ORDER BY month`;
  if (!rows.length) return empty(label+' için kayıt bulunamadı. Bu, sıfır saat anlamına gelmez.');
  if (rows.some(r=>r.hours==null || r.total==null)) return empty('Eksik saat verisi nedeniyle toplam doğrulanamadı.');
  return { outcome:'success', next: { ...intent, name: fold(person.name), confirm: undefined }, answer:clean(person.name)+' — '+label+' • Personel Yönetimi\n\n'+
    'Kayıtlı toplam fazla mesai: '+rows[0]!.total+' saat.'+
    (month ? '' : '\n\nKayıt bulunan aylar: '+rows.map(r=>r.month+'. ay: '+r.hours+' saat').join(', ')) };
}

// Local-only message metadata: never include these turns in model history.
export function personnelMessageMarker(next?: Intent) {
  return { localPersonnelFM: true as const, ...(next ? { pending: Object.fromEntries(Object.entries(next).filter(([, value]) => value !== undefined)) as Intent, expiresAt: Date.now()+300000 } : {}) };
}
export function isPersonnelMessage(value: unknown): boolean {
  return !!value && typeof value === 'object' && (value as Record<string, unknown>).localPersonnelFM === true;
}
export function pendingPersonnelMessage(value: unknown): Intent | undefined {
  if (!isPersonnelMessage(value)) return;
  const marker = value as { pending?: Intent; expiresAt?: number };
  if (typeof marker.expiresAt !== 'number' || marker.expiresAt <= Date.now()) return;
  return marker.pending;
}
