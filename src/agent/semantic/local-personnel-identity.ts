// Local identity lookup only; callers must enforce tenant and user authorization.
// Never pass the returned identity or candidate list to an external model.
type Read = { $queryRaw<T>(query: TemplateStringsArray, ...values: unknown[]): PromiseLike<T>; $queryRawUnsafe?<T>(query: string, ...values: unknown[]): PromiseLike<T> };
import type { SqlSchema, SqlRelationship } from './sql-query-validator.js';

export type LocalPersonnel = { id: string; name: string };
type Person = LocalPersonnel;
export const personnelIdPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

// A direct personnel key is permitted for an already-resolved identity, or a bounded, authorized set lookup.
// Fact sources still require a verified many-to-one relationship.
export function approvedPersonnelIdentityColumn(source: string, column: string, include: boolean,
  schema: SqlSchema, relationships: readonly SqlRelationship[], boundedLookup = false): boolean {
  const parts = column.split('.');
  const entry = parts.length === 3 && parts.slice(0, 2).join('.') === source
    ? schema[source]?.columns[parts[2]!] : undefined;
  if (!entry || entry.type !== 'uuid' || entry.classification !== 'PERSONAL' || entry.selectable) return false;
  if (source === 'public.personnel' && column === 'public.personnel.id') return !include || boundedLookup;
  return relationships.some(rule => rule.cardinality === 'many-to-one' && !rule.castToTextOrigin &&
    rule.many === source && rule.one === 'public.personnel' &&
    rule.columns.split('=').includes(column) && rule.columns.split('=').includes('public.personnel.id'));
}
export type IdentityMatch = { status: 'exact'; person: Person } | { status: 'suggestion'; person: Person } | { status: 'missing' } | { status: 'ambiguous' } | { status: 'limit' };
export const fold = (s: string) => s.toLowerCase().replace(/ı/g, 'i').normalize('NFD')
  .replace(/\p{M}/gu, '').replace(/\s+/g, ' ').trim();
function near(a: string, b: string) {
  if (a.length > b.length) return near(b, a);
  if (b.length - a.length > 1 || a.length < 6) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  return a.slice(i + Number(a.length === b.length)) === b.slice(i + 1);
}

export async function readLocalPersonnelDirectory(db: Read): Promise<Person[]> {
  return db.$queryRaw<Person[]>`
    SELECT id, first_name || ' ' || last_name AS name FROM public.personnel
    WHERE first_name IS NOT NULL AND last_name IS NOT NULL
      LIMIT 20001`;
}

export async function resolveLocalPersonnelIdentity(db: Read, name: string): Promise<IdentityMatch> {
  const people = await readLocalPersonnelDirectory(db);
  if (people.length > 20000) return { status: 'limit' };
  const exact = people.filter(p => fold(p.name) === fold(name));
  const candidates = exact.length ? exact : people.filter(p => near(fold(name), fold(p.name)));
  if (!candidates.length) return { status: 'missing' };
  if (candidates.length !== 1) return { status: 'ambiguous' };
  return { status: exact.length ? 'exact' : 'suggestion', person: candidates[0]! };
}

export async function resolveLocalPersonnelNames(db: Read, ids: readonly string[]) {
  if (!ids.length || !db.$queryRawUnsafe) return new Map<string, string>();
  const rows = await db.$queryRawUnsafe<Array<Person>>(
    'SELECT id, first_name || \' \' || last_name AS name FROM public.personnel WHERE id = ANY($1::uuid[])', [...new Set(ids)],
  );
  return new Map(rows.filter((row) => row.id && row.name).map(({ id, name }) => [id, name]));
}
