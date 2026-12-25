import type { SqlSchema } from './sql-query-validator.js';

export const ATOMIC_SQL_RELATIONS = [
  'report_assistant.reports', 'public.daily_reports', 'public.departments', 'public.fm_monthly_records',
  'public.personnel', 'public.attendance_devamsiz_deliveries', 'public.attendance_devamsiz_runs',
  'public.attendance_notification_recipients', 'public.attendance_recipient_assignments',
] as const;

// Fixed authorization boundary; the database columns and types are checked at startup.
export const ATOMIC_SQL_SCHEMA: SqlSchema = {
  'report_assistant.reports': { columns: Object.fromEntries([
    ['id','text','PERSONAL',false], ['report_date','date','INTERNAL',true], ['status','text','INTERNAL',true],
    ['actual_quantity','numeric','AGGREGATE',true], ['actual_manday','numeric','AGGREGATE',true], ['manhour','numeric','AGGREGATE',true],
    ['overtime_manhour','numeric','AGGREGATE',true], ['total_manhour','numeric','AGGREGATE',true], ['unit','text','INTERNAL',true],
    ['type_code','text','INTERNAL',true], ['kks','text','INTERNAL',true], ['name_of_work','text','INTERNAL',true], ['tp_activity','text','INTERNAL',true],
    ['tp_detail','text','INTERNAL',true], ['company','text','INTERNAL',true], ['crew_region','text','INTERNAL',true], ['worker_type','text','INTERNAL',true], ['shift','text','INTERNAL',true],
  ].map(([name,type,classification,selectable]) => [name, { type, classification, selectable }])) },
  'public.daily_reports': { columns: Object.fromEntries([
    ['id','uuid','PERSONAL',false], ['department_id','uuid','PERSONAL',false],
  ].map(([name,type]) => [name, { type, classification: 'PERSONAL' as const, selectable: false }])) },
  'public.departments': { columns: { id: { type:'uuid',classification:'PERSONAL',selectable:false }, name: { type:'text',classification:'INTERNAL',selectable:true } } },
  'public.fm_monthly_records': { columns: Object.fromEntries([
    ['id','uuid','PERSONAL',false], ['personnel_id','uuid','PERSONAL',false], ['year','integer','INTERNAL',true], ['month','integer','INTERNAL',true],
    ['company_name','text','INTERNAL',true], ['department_name','text','INTERNAL',true], ['division_name','text','INTERNAL',true],
    ['master_department_name','text','INTERNAL',true], ['master_division_name','text','INTERNAL',true], ['tcentral_personnel_type','text','INTERNAL',true],
    ['occupation_group','text','INTERNAL',true], ['attendance_days','numeric','AGGREGATE',true], ['normal_working_days','numeric','AGGREGATE',true],
    ['normal_fm_ratio','numeric','AGGREGATE',true], ['fm_record_count','integer','AGGREGATE',true], ['total_fm_hours','numeric','AGGREGATE',true],
    ['fm_limit_hours','numeric','AGGREGATE',true], ['excess_fm_hours','numeric','AGGREGATE',true], ['limit_status','text','INTERNAL',true], ['needs_review','boolean','INTERNAL',true],
  ].map(([name,type,classification,selectable]) => [name, { type, classification, selectable }])) },
  'public.personnel': { columns: { id: { type:'uuid',classification:'PERSONAL',selectable:false }, personnel_type: { type:'text',classification:'INTERNAL',selectable:true }, is_active: { type:'boolean',classification:'INTERNAL',selectable:true },
    title: { type:'text',classification:'INTERNAL',selectable:true },
    department: { type:'text',classification:'INTERNAL',selectable:true },
    division: { type:'text',classification:'INTERNAL',selectable:true },
    location: { type:'text',classification:'INTERNAL',selectable:true },
    hired_at: { type:'date',classification:'INTERNAL',selectable:true }
  } },
  'public.attendance_devamsiz_runs': { columns: Object.fromEntries([
    ['id','uuid','PERSONAL',false], ['work_date','date','INTERNAL',true], ['schedule_slot','text','INTERNAL',true], ['started_at','timestamptz','INTERNAL',true], ['finished_at','timestamptz','INTERNAL',true],
    ...['duration_ms','fetched_count','devamsiz_count','email_recipient_count','email_sent_count','unrouted_count','identity_matched_count','unresolved_identity_count','unresolved_assignment_count','skipped_count','duplicate_count'].map((n)=>[n,'integer','AGGREGATE',true]),
    ...['state','email_status','error_code'].map((n)=>[n,'text','INTERNAL',true]),
  ].map(([name,type,classification,selectable]) => [name,{type,classification,selectable}])) },
  'public.attendance_devamsiz_deliveries': { columns: Object.fromEntries([
    ['id','uuid','PERSONAL',false], ['run_id','uuid','PERSONAL',false], ['recipient_id','uuid','PERSONAL',false],
    ...['delivery_kind','state','error_code'].map((n)=>[n,'text','INTERNAL',true]),
    ...['attempt_count'].map((n)=>[n,'integer','AGGREGATE',true]),
    ...['started_at','finished_at','smtp_accepted_at'].map((n)=>[n,'timestamptz','INTERNAL',true]),
  ].map(([name,type,classification,selectable=true]) => [name,{type,classification,selectable}])) },
  'public.attendance_notification_recipients': { columns: Object.fromEntries([
    ['id','uuid','PERSONAL',false], ['name','text','INTERNAL',true], ['company','text','INTERNAL',true], ['department','text','INTERNAL',true], ['is_active','boolean','INTERNAL',true],
  ].map(([name,type,classification,selectable]) => [name,{type,classification,selectable}])) },
  'public.attendance_recipient_assignments': { columns: Object.fromEntries([
    ['id','uuid','PERSONAL',false], ['recipient_id','uuid','PERSONAL',false], ['valid_from','timestamptz','INTERNAL',true], ['valid_to','timestamptz','INTERNAL',true],
  ].map(([name,type,classification,selectable]) => [name,{type,classification,selectable}])) },
};

// Organization label systems are separate populations; never union or substitute them.
export const FM_ORGANIZATION_FIELDS = {
  monthly: { department: 'public.fm_monthly_records.department_name', division: 'public.fm_monthly_records.division_name' },
  master: { department: 'public.fm_monthly_records.master_department_name', division: 'public.fm_monthly_records.master_division_name' },
} as const;

// Business-owned units for the model's query review and generation context.
export const ATOMIC_METRIC_UNITS: Readonly<Record<string, string>> = Object.freeze({
  ...Object.fromEntries(['manhour', 'overtime_manhour', 'total_manhour'].map(name => [`report_assistant.reports.${name}`, 'person_hour'])),
  'report_assistant.reports.actual_manday': 'person_day',
  ...Object.fromEntries(['total_fm_hours', 'excess_fm_hours', 'fm_limit_hours'].map(name => [`public.fm_monthly_records.${name}`, 'person_hour'])),
  ...Object.fromEntries(['attendance_days', 'normal_working_days'].map(name => [`public.fm_monthly_records.${name}`, 'person_day'])),
});

export const RECORDED_EXCESSES: Readonly<Record<string, { actual: string; limit: string }>> = {
  'public.fm_monthly_records.excess_fm_hours': {
    actual: 'public.fm_monthly_records.total_fm_hours', limit: 'public.fm_monthly_records.fm_limit_hours',
  },
};

export const ATOMIC_SQL_BUSINESS_CONTEXT = `
Verified business metadata for interpreting the authorized data (it does not grant access):

Fazla Mesai — public.fm_monthly_records contains processed monthly overtime records. total_fm_hours is recorded overtime hours; fm_limit_hours is the corresponding overtime limit; excess_fm_hours is the amount recorded beyond that limit. year and month identify the calendar month. Each monthly row represents one employee in that month. Projecting all three fields for a single month is a record lookup, without any join or additional aggregation. A missing operand leaves the comparison unknown. These measures answer different questions and must not be substituted for one another. Department, division, and company columns are stored labels; no relationship to Daily Reports or public.departments is verified. For dated monthly FM requests, department_name is the monthly project department (Proje Müdürlüğü), division_name is the monthly division (Bölüm). Use master_department_name/master_division_name only when the user explicitly asks for the master organization assignment; do not assume it represents the same population. A project department and a division with similar labels must not be combined or substituted.

Personnel — public.personnel contains personnel records with current organizational labels, job title, work location, employment date, type and active status. Use these dimensions for authorized workforce aggregate queries. Current personnel labels are not historical monthly FM labels. Join FM records to personnel only through the verified relationship and preserve the requested time scope. Use parameterized filters and case-insensitive matching for textual organizational labels. Do not infer personal identities from these dimensions.

Personnel analytics rules:
- For distinct employee counts use COUNT(DISTINCT personnel.id) or COUNT(DISTINCT fm_monthly_records.personnel_id) within the requested population. FM participation is not the entire workforce. Do not add an active-personnel filter unless requested.
- For monthly overtime cohorts, filter the requested year and month, group internally by the protected personnel key when needed, and count qualifying distinct employees. Do not expose protected keys or infer names from job titles. Named results require the runtime personnel identity capability; the model receives only opaque request-scoped references, and authorized labels are enriched locally after validated execution. This catalog alone does not grant identity access.
- For employees exceeding their recorded overtime limits, use excess_fm_hours > 0 or compare total_fm_hours with fm_limit_hours at the record grain. Count distinct personnel rather than records when asked for people. Do not treat needs_review as proof of exceeding a limit.
- Use stored FM department labels for historical FM grouping; use current personnel.department only when the question requests current organizational assignment. Do not silently combine the two populations or label systems.
- attendance_days and normal_working_days are day measures, not hours. Neither their difference nor missing card scans establishes absence. The formula and weighting of normal_fm_ratio are not verified here; do not average it or derive normal working hours from it. Monthly records cannot establish a daily breakdown.
- Notification recipient identity is not absent employee identity. Do not use notification delivery counts or repeated schedule slots as distinct absence events. Daily FM, individual absence, and violations require separately approved and verified sources; do not substitute unrelated tables.

Daily Reports — report_assistant.reports contains report-level work measurements. report_date is the report date; manhour is regular work hours, overtime_manhour is overtime hours, total_manhour is total person-hours, and actual_manday is person-days. actual_quantity is meaningful only with its unit. Do not treat these as FM processed monthly records. public.daily_reports is the parent report record; its department_id can be related to public.departments only through the verified relationship. The report view's id can be related to the parent record only through the verified relationship.

Devamsızlık — public.attendance_devamsiz_runs records TCentral absence-processing runs. work_date is the scheduled date and started_at/finished_at are processing timestamps. Its counters describe one processing run, not distinct absent people or absence days. Deliveries, recipients, and assignments describe notification and routing activity. These tables do not contain person/day absence events, so absence rates, repeated-person absence, and absent-person lists cannot be calculated from them.

Use only measures and relationships supported by this metadata and the live authorized catalog. Values absent from a source are unknown, not zero. Keep personal identifiers protected. Perform requested calculations in PostgreSQL and return only fields authorized by the schema.
`.trim();
