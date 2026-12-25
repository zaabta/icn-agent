// Presentation only: never change field identity or calculate from display values.
export type Presentation = { locale: 'tr' | 'en' | 'ar'; field?: string };
export function presentationFor(request: string, field?: string): Presentation {
  const locale = /[\u0600-\u06ff]/.test(request) ? 'ar' : /[çğıöşüİÇĞÖŞÜ]|\b(toplam|mesai|saat|kaç|listele|ayında|departman|hesapla|nedir)\b/i.test(request) ? 'tr' : 'en';
  return { locale, field };
}
const words: Record<string, string> = { department: 'Departman', name: 'Adı', total: 'Toplam', fm: 'Fazla Mesai', hours: 'Saat', hour: 'Saat', count: 'Sayısı', personnel: 'Personel', company: 'Şirket', year: 'Yıl', month: 'Ay', average: 'Ortalama', working: 'Çalışma', days: 'Gün', limit: 'Limit', excess: 'Aşım', status: 'Durum', date: 'Tarih', division: 'Bölüm', label: 'Adı', overtime: 'Fazla Mesai' };
export function displayField(field: string, locale: Presentation['locale']): string {
  const semanticLabels: Record<string, [string, string, string]> = {
    personnel_ref: ['Personel Adı', 'Personnel Name', 'اسم الموظف'],
    semantic_rank: ['Sıra', 'Rank', 'الترتيب'],
    measure_value: ['Değer', 'Value', 'القيمة'],
    row_count: ['Kayıt Sayısı', 'Record Count', 'عدد السجلات'],
    total_fm_hours: ['Toplam Fazla Mesai (Saat)', 'Total Overtime (Hours)', 'إجمالي العمل الإضافي (ساعة)'],
    excess_fm_hours: ['Limit Aşımı (Saat)', 'Overtime Above Limit (Hours)', 'تجاوز الحد (ساعة)'],
    fm_limit_hours: ['Fazla Mesai Limiti (Saat)', 'Overtime Limit (Hours)', 'حد العمل الإضافي (ساعة)'],
    first_period_value: ['İlk Dönem', 'First Period', 'الفترة الأولى'],
    second_period_value: ['İkinci Dönem', 'Second Period', 'الفترة الثانية'],
    difference: ['Fark', 'Difference', 'الفرق'],
    percentage_change: ['Değişim (%)', 'Change (%)', 'التغير (%)'],
  };
  field = field.replace(/^dimension_\d+_/, '');
  const label = Object.hasOwn(semanticLabels, field) ? semanticLabels[field] : undefined;
  if (label) return label[locale === 'tr' ? 0 : locale === 'ar' ? 2 : 1];
  const tokens = field.replace(/([a-z])([A-Z])/g, '$1_$2').split(/_+/).filter(Boolean);
  if (locale === 'tr' && tokens.length > 1 && ['name','label'].includes(tokens[tokens.length-1])) tokens.pop();
  return tokens.map(t => locale === 'tr' && Object.hasOwn(words,t.toLowerCase()) ? words[t.toLowerCase()] : t.charAt(0).toUpperCase()+t.slice(1)).join(' ');
}
// Group decimal digits as strings, preserving precision and trailing zeros.
export function displayNumber(value: unknown, locale: Presentation['locale']): unknown {
  if (typeof value !== 'string' && typeof value !== 'number') return value;
  const m = /^(-?)(\d+)(?:\.(\d+))?$/.exec(String(value));
  if (!m) return value;
  return m[1] + m[2].replace(/\B(?=(\d{3})+(?!\d))/g, locale === 'tr' ? '.' : ',') + (m[3] === undefined ? '' : (locale === 'tr' ? ',' : '.') + m[3]);
}
type RowInput = {
  raw: any; protectedResult: any; fields: readonly string[];
  onReject?: (reason: string) => void; presentation?: Presentation;
  authorized: boolean; allowIntentionalTopN?: boolean; restore: (value: unknown) => unknown;
};
export function renderCompleteRows(input: RowInput): string | undefined {
  return renderRows(input, false);
}

export function renderCappedComparison(input: RowInput): string | undefined {
  const { raw, fields } = input;
  if (!raw?.recordOutputs || raw.resultScope !== 'all_matching' || raw.limitReached !== true ||
      raw.sqlReview?.decision !== 'accept' || raw.execution?.status !== 'completed' ||
      raw.provenance?.limitReached !== true || raw.provenance.appliedLimit !== raw.rowCount ||
      raw.columns?.length !== fields.length || !Object.keys(raw.recordOutputs).every(field => fields.includes(field)))
    return undefined;
  const table = renderRows(input, true);
  if (!table) return undefined;
  const n = raw.rowCount;
  const notice = {
    tr: `Sorgu sınırına ulaşıldı. ${n} satır gösteriliyor. Başka kayıtlar olabilir.`,
    ar: `بلغ الاستعلام حد العرض. يظهر ${n} صف، وقد توجد سجلات أخرى.`,
    en: `Query limit reached. Showing ${n} rows. More records may exist.`,
  }[input.presentation?.locale ?? 'en'];
  return notice + '\n\n' + table;
}

function renderRows(input: RowInput, capped: boolean): string | undefined {
  const { raw, protectedResult, fields, authorized, restore } = input;
  const reject = (reason: string) => { input.onReject?.(reason); return undefined; };
  if (!authorized) return reject('authorization_or_execution_contract');
  if (!raw) return reject('missing_result');
  if (raw.contextTruncated) return reject('source_truncated');
  const intentionalTopN = input.allowIntentionalTopN === true && raw.resultScope === 'requested_top_n' &&
    raw.orderedTopNEligible === true && raw.hasOrdering === true;
  if (!intentionalTopN && !capped) {
    if (raw.limitReached !== false) return reject('limit_not_excluded');
    if (raw.resultScope !== 'all_matching') return reject('result_scope_not_all_matching');
  }
  if (!Array.isArray(raw.rows) || raw.rowCount !== raw.rows.length || raw.rows.length < 1 || raw.rows.length > 100)
    return reject('row_count_contract');
  if (!Array.isArray(protectedResult?.rows) || protectedResult.rows.length !== raw.rows.length)
    return reject('protected_row_count');
  if (!fields.length || new Set(fields).size !== fields.length ||
      !fields.every(field => raw.columns?.some((column: any) => column.name === field)))
    return reject('field_contract');
  const rows = protectedResult.rows;
  if (!rows.every((row: any) => row && fields.every(field => Object.hasOwn(row, field) &&
      (row[field] === null || ['string', 'number', 'boolean'].includes(typeof row[field])))))
    return reject('protected_cell_contract');
  const escape = (value: unknown) => String(value ?? '—').replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]!))
    .replace(/\\/g, '\\\\').replace(/\|/g, '\\|').replace(/[\r\n]+/g, ' ').replace(/([`*_\[\]])/g, '\\$1');
  const restored = rows.map((row: any) => fields.map(field => restore(row[field])));
  if (restored.some((row: unknown[]) => row.some(value => value !== null && !['string', 'number', 'boolean'].includes(typeof value) ||
      /⟪ICN_|⟦VALUE:|\[FR_|ICNCELL_/.test(String(value))))) return reject('restoration_contract');
  const line = (row: readonly unknown[]) => '| ' + row.map(escape).join(' | ') + ' |';
  const locale = input.presentation?.locale;
  const headers = locale ? fields.map(field => {
    const measure = field === 'measure_value' && typeof raw.semanticMeasureColumn === 'string' &&
      /^[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*$/.test(raw.semanticMeasureColumn)
      ? raw.semanticMeasureColumn.split('.').at(-1)! : field;
    const source = capped && Object.hasOwn(raw.recordOutputs, field) ? raw.recordOutputs[field] : undefined;
    const label = displayField(typeof source === 'string' && source.includes('.') ? source.split('.').at(-1)! : measure, locale);
    const aggregations: Record<string, [string, string, string]> = {
      avg: ['Ortalama', 'Average', 'المتوسط'], min: ['En düşük', 'Minimum', 'الأدنى'],
      max: ['En yüksek', 'Maximum', 'الأعلى'],
    };
    const aggregation = field === 'measure_value' && typeof raw.semanticMeasureOperation === 'string' && Object.hasOwn(aggregations, raw.semanticMeasureOperation)
      ? aggregations[raw.semanticMeasureOperation] : undefined;
    return aggregation ? aggregation[locale === 'tr' ? 0 : locale === 'ar' ? 2 : 1] + ' – ' + label : label;
  }) : fields;
  const uniqueHeaders = headers.map((header, i) => headers.indexOf(header) === headers.lastIndexOf(header) ? header :
    `${header} (${headers.slice(0, i + 1).filter(value => value === header).length})`);
  const displayRows = locale ? restored.map((row: unknown[]) => row.map((value, i) => raw.columns.some((c: any) => c.name === fields[i] && ['number', 'integer'].includes(c.type)) ? displayNumber(value, locale) : value)) : restored;
  const answer = [line(uniqueHeaders), line(fields.map(() => '---')), ...displayRows.map(line)].join('\n');
  return answer.length <= 100_000 ? answer : reject('output_size_limit');
}

// Render only an already restored scalar. Do not guess units or expose raw schema names.
export function renderLocalScalar(kind: string, restored: unknown, presentation?: Presentation): string | undefined {
  if (typeof restored !== 'string' || !/^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(restored) || !Number.isFinite(Number(restored))) return undefined;
  const labels: Record<string, string> = { count: 'COUNT', distinct_count: 'DISTINCT COUNT', sum: 'SUM', avg: 'AVG', min: 'MIN', max: 'MAX', difference: 'Δ', percentage: 'Δ%' };
  if (!Object.hasOwn(labels, kind)) return undefined;
  if (presentation) {
    const { locale, field } = presentation;
    const localized: Record<string, string[]> = { sum: ['Toplam','Total','المجموع'], avg: ['Ortalama','Average','المتوسط'], count: ['Sayı','Count','العدد'], distinct_count: ['Benzersiz değer sayısı','Distinct count','عدد القيم المختلفة'], min: ['En düşük değer','Minimum','أقل قيمة'], max: ['En yüksek değer','Maximum','أعلى قيمة'], difference: ['Fark','Difference','الفرق'], percentage: ['Yüzdelik değişim','Percentage change','التغير المئوي'] };
    const label = localized[kind][locale === 'tr' ? 0 : locale === 'ar' ? 2 : 1];
    const metric = field ? ` (${displayField(field, locale)})` : '';
    const number = displayNumber(restored, locale);
    return `**${label}${metric}:** ${kind === 'percentage' && locale === 'tr' ? '%' : ''}${number}${kind === 'percentage' && locale !== 'tr' ? '%' : ''}`;
  }
  return `**${labels[kind]}:** ${restored}${kind === 'percentage' ? '%' : ''}`;
}

// A single aggregate cell is already calculated by SQL; never count its rows.
export function renderVerifiedScalar(input: Parameters<typeof renderCompleteRows>[0]): string | undefined {
  const { raw, protectedResult, restore } = input;
  if (!input.authorized || raw?.resultScope !== 'all_matching' || raw.limitReached !== false || raw.contextTruncated ||
      raw.rowCount !== 1 || raw.rows?.length !== 1 || raw.columns?.length !== 1 || protectedResult?.rows?.length !== 1) return;
  const column = raw.columns[0];
  if (column.classification !== 'AGGREGATE' || !['number', 'integer'].includes(column.type)) return;
  const field = column.name;
  if (!Object.hasOwn(protectedResult.rows[0], field)) return;
  const value = restore(protectedResult.rows[0][field]);
  const original = raw.rows[0][field];
  if (value === null && original === null) return input.presentation?.locale === 'tr' ? 'Doğrulanmış sayısal değer bulunamadı.' : 'No verified numeric value.';
  if (!['string', 'number'].includes(typeof value) || !/^-?\d+(?:\.\d+)?$/.test(String(value)) || String(value) !== String(original)) return;
  return renderCompleteRows({ ...input, fields: [field] });
}
