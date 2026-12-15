// DeepPVMapper MCP server
//
// Exposes the public OpenPVMapper registry of rooftop / car-park canopy PV installations (release 2027.01) as
// MCP tools, so an LLM/agent can query real French solar data instead of guessing. It only reads the public API
// (PostgREST tables and RPCs, publishable key); see https://deeppvmapper.fr/content/data-documentation.html
//
// Deployed as a Supabase Edge Function; the MCP endpoint is /functions/v1/mcp/mcp.

import { McpServer, StreamableHttpTransport } from 'mcp-lite'
import { z } from 'zod'
import { Hono } from 'hono'

// --- Config -------------------------------------------------------------
//
// The key is a Supabase "publishable" key: it is meant to be public and only grants access to the read-only
// public resources. Override with `supabase secrets set` if the project or key ever changes.

// This file runs under Deno (Supabase Edge Functions) and, via stdio.ts, under Node (used by the
// Glama build). `readEnv` hides the difference.
// deno-lint-ignore no-explicit-any
const runtime = globalThis as any
function readEnv(name: string): string | undefined {
  return runtime.Deno?.env?.get(name) ?? runtime.process?.env?.[name]
}

const API_URL = readEnv('DEEPPVMAPPER_API_URL') ?? 'https://zelhliylrlktnasircwp.supabase.co'
const API_KEY =
  readEnv('DEEPPVMAPPER_API_KEY') ?? 'sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi'

const RELEASE = '2027.01'

const DATA_QUALITY_NOTE =
  `Data quality note (release ${RELEASE}): a multi-source registry, not an exhaustive inventory — some ` +
  'installations are missing, so no record does not mean no panels. Every record carries a `confidence` ' +
  '(probability that it is real PV: 1 = validated by a human or an energy certificate, otherwise a calibrated ' +
  'model estimate). Measured precision of the default view: 77% of records, 87% of the capacity; 95% for ' +
  'records seen by 2+ sources; 87% at confidence >= 0.5 and 95% at confidence >= 0.9. kwp, surface, tilt and ' +
  'azimuth are estimates, not surveyed values. Call get_data_quality_reference before assessing fitness for a ' +
  'specific use case.'

// Source registry (`sources_list` holds the names, `sources` the codes, e.g. "0,1,8").
// `sources` answers "where do we have this installation?": each source is a dataset or process that contains it.
const SOURCES_MEANING =
  'The `sources_list` field answers "where do we have this installation?": each entry is a dataset or ' +
  'process that contains it (the `sources` field holds the same as codes). Example: ["dpvm","frpv"] = present ' +
  'in both DeepPVMapper and FRPV; ["dpvm","dpe"] = detected by DeepPVMapper and declared in an energy ' +
  'performance certificate.'

const SOURCE_CATALOG = [
  {
    code: '0',
    key: 'dpvm',
    name: 'DeepPVMapper (DPVM)',
    aliases: ['dpvm', 'deeppvmapper', 'deep pv mapper', 'kasmi', 'kasmi et al', 'kasmi et al.', 'pipeline'],
    origin:
      'Detections of the DeepPVMapper aerial-imagery pipeline (Kasmi et al.). Release 2027.01: version 2.0 run ' +
      'on the latest IGN imagery of each of the 96 départements (2023 to 2026); each installation is then looked ' +
      'up on every older IGN vintage since 2005 to date it. Code: https://github.com/gabrielkasmi/deeppvmapper — ' +
      'PhD thesis: https://theses.fr/2024UPSLM027',
  },
  {
    code: '1',
    key: 'frpv',
    name: 'FRPV reference dataset (Thébault et al.)',
    aliases: ['frpv', 'thebault', 'thébault', 'thebault et al', 'thebault et al.', 'thebaud', 'thebaud et al',
      'applied energy', 'comprehensive building-wise rooftop photovoltaic system detection'],
    origin:
      'Building-wise rooftop PV detections from Thébault et al. (2025), "A comprehensive building-wise rooftop ' +
      'photovoltaic system detection in heterogeneous urban and rural areas: application to French ' +
      'territories", Applied Energy 388, 125630. https://www.sciencedirect.com/science/article/pii/S0306261925003605',
  },
  {
    code: '2',
    key: 'osm',
    name: 'OpenStreetMap (OSM)',
    aliases: ['osm', 'openstreetmap', 'open street map'],
    origin: 'PV installations mapped in OpenStreetMap (© OpenStreetMap contributors, ODbL), as of the release.',
  },
  {
    code: '3',
    key: 'correction',
    name: 'Manual correction',
    aliases: ['correction', 'manual', 'manual correction', 'manual corrections', 'annotation', 'annotations'],
    origin: 'Installations drawn or corrected by hand by the maintainers (including reviewed community edits).',
  },
  {
    code: '4',
    key: 'annotation_recall',
    name: 'Recall annotation campaign',
    aliases: ['annotation_recall', 'recall', 'recall sample', 'recall samples', 'recall annotation', 'recall_sample'],
    origin:
      'Installations found by hand during recall annotation campaigns (exhaustive annotation of sample areas), ' +
      'missed by the other sources.',
  },
  {
    code: '6',
    key: 'pvcheck',
    name: 'PV Check community votes',
    aliases: ['pvcheck', 'pv check', 'community', 'votes', 'game'],
    origin:
      'Installations confirmed by the community on PV Check (https://deeppvmapper.fr/game/), where players ' +
      'vote on aerial images; an installation is validated or removed once enough concordant votes are cast.',
  },
  {
    code: '7',
    key: 'verif_mr',
    name: 'Expert verification',
    aliases: ['verif_mr', 'expert', 'expert check', 'expert verification', 'verification'],
    origin: 'Installations checked one by one by an expert annotator on aerial imagery.',
  },
  {
    code: '8',
    key: 'dpe',
    name: 'Energy performance certificates (DPE)',
    aliases: ['dpe', 'energy certificate', 'energy performance certificate', 'ademe', 'diagnostic'],
    origin:
      'Energy performance certificates (DPE, ADEME open data) declaring a PV installation on the building; ' +
      'they confirm the installation and give a date bound.',
  },
]

const SOURCE_KEYS = SOURCE_CATALOG.map((s) => s.key)

// Accepts a code (number or string) or a name/key/alias, case-insensitively.
function resolveSource(input: number | string) {
  const norm = String(input).trim().toLowerCase()
  const hit = SOURCE_CATALOG.find(
    (s) => s.code === norm || s.key === norm || s.name.toLowerCase() === norm ||
      s.aliases.some((a) => a.toLowerCase() === norm),
  )
  if (!hit) {
    const valid = SOURCE_CATALOG.map((s) => `${s.key} (${s.code})`).join(', ')
    throw new Error(`Unknown source "${input}". Valid sources: ${valid}. Call get_source_reference for aliases.`)
  }
  return hit
}

function decodeSourceNames(list: unknown) {
  if (!Array.isArray(list)) return []
  return list.map((k) => {
    const s = SOURCE_CATALOG.find((x) => x.key === k)
    return { key: k, code: s?.code ?? null, name: s?.name ?? 'unknown source' }
  })
}

async function callRest(path: string, params: [string, string][]) {
  const url = new URL(`${API_URL}/rest/v1/${path}`)
  for (const [k, v] of params) url.searchParams.append(k, v)
  const res = await fetch(url, {
    headers: { apikey: API_KEY, Authorization: `Bearer ${API_KEY}` },
  })
  if (!res.ok) throw new Error(`DeepPVMapper API error ${res.status}: ${await res.text()}`)
  return res.json()
}

// Like callRest, but asks PostgREST for the exact total match count (via the
// `Prefer: count=exact` / `Content-Range` mechanism) while only actually
// fetching up to `rangeEnd + 1` rows.
async function callRestWithCount(path: string, params: [string, string][], rangeEnd: number) {
  const url = new URL(`${API_URL}/rest/v1/${path}`)
  for (const [k, v] of params) url.searchParams.append(k, v)
  const res = await fetch(url, {
    headers: {
      apikey: API_KEY,
      Authorization: `Bearer ${API_KEY}`,
      Prefer: 'count=exact',
      Range: `0-${rangeEnd}`,
    },
  })
  if (!res.ok) throw new Error(`DeepPVMapper API error ${res.status}: ${await res.text()}`)
  const rows = (await res.json()) as Array<Record<string, unknown>>
  const contentRange = res.headers.get('content-range') // e.g. "0-4999/12345" or "0-4999/*"
  let totalCount: number | null = null
  if (contentRange) {
    const m = contentRange.match(/\/(\d+|\*)$/)
    if (m && m[1] !== '*') totalCount = parseInt(m[1], 10)
  }
  return { rows, totalCount }
}

async function callRpc(fn: string, body: Record<string, unknown>) {
  const res = await fetch(`${API_URL}/rest/v1/rpc/${fn}`, {
    method: 'POST',
    headers: {
      apikey: API_KEY,
      Authorization: `Bearer ${API_KEY}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(`DeepPVMapper API error ${res.status}: ${await res.text()}`)
  return res.json()
}

function textContent(payload: unknown) {
  return { content: [{ type: 'text' as const, text: JSON.stringify(payload, null, 2) }] }
}

function errorContent(err: unknown) {
  return {
    content: [
      { type: 'text' as const, text: `Error: ${err instanceof Error ? err.message : String(err)}` },
    ],
    isError: true,
  }
}

function pct(part: number | null, whole: number | null): number | null {
  if (part === null || whole === null || whole === 0) return null
  return Math.round((part / whole) * 1000) / 10
}

// Quality summary of a batch of fetched rows: how much to trust THIS query's results.
type QualityRow = { n_sources?: number; validated?: boolean | null; confidence?: number | null; kwp?: number | null }

function computeQualitySummary(rows: QualityRow[]) {
  const n = rows.length
  if (n === 0) return { sample_size: 0 }
  let multi = 0, validated = 0, confSum = 0, confN = 0, kwpSum = 0, kwpConf = 0
  for (const r of rows) {
    if (typeof r.n_sources === 'number' && r.n_sources >= 2) multi++
    if (r.validated === true) validated++
    if (typeof r.confidence === 'number') {
      confSum += r.confidence
      confN++
      if (typeof r.kwp === 'number') { kwpSum += r.kwp; kwpConf += r.kwp * r.confidence }
    }
  }
  return {
    sample_size: n,
    pct_seen_by_2plus_sources: pct(multi, n),
    pct_validated: pct(validated, n),
    mean_confidence: confN ? Math.round((confSum / confN) * 1000) / 1000 : null,
    expected_real_pv_records: Math.round(confSum),
    expected_real_pv_kwp: Math.round(kwpConf),
    note: 'expected_* = sum of confidence: the number of records (or kWp) expected to be real PV.',
  }
}

// --- Filters shared by search / count / aggregate ---------------------------------------------------------------

const DetectionFilterFields = {
  dpt: z.string().optional().describe('French département code, e.g. "33" (Gironde), "2A".'),
  insee: z.string().optional().describe('INSEE commune code, e.g. "33063" (Bordeaux).'),
  min_kwp: z.number().optional().describe('Minimum estimated capacity, in kWp.'),
  max_kwp: z.number().optional().describe('Maximum estimated capacity, in kWp.'),
  min_confidence: z
    .number()
    .min(0)
    .max(1)
    .optional()
    .describe(
      'Minimum confidence (probability that the record is real PV). 0.5 keeps 84% of the records and 92% of ' +
        'the capacity at 87% measured precision; 0.9 keeps 55% / 77% at 95%.',
    ),
  validated_only: z
    .boolean()
    .optional()
    .describe('true = only records validated by a human (PV Check, expert, manual) or an energy certificate.'),
  include_removed: z
    .boolean()
    .optional()
    .describe(
      'true = also include removed records (validated = false: ground-mounted plants, false positives, ' +
        'duplicates). Default false: the default view (validated is not false), which is what all figures use.',
    ),
  quality_filter: z
    .boolean()
    .optional()
    .describe('true = only records seen by 2 or more sources (n_sources >= 2; 95% measured precision).'),
  cross_validated: z.boolean().optional().describe('Alias of quality_filter, kept for backward compatibility.'),
  sources_include: z
    .array(z.union([z.number().int(), z.string()]))
    .optional()
    .describe(
      'Only records present in ALL of these sources. Names or codes, case-insensitive: dpvm (0), frpv (1), ' +
        'osm (2), correction (3), annotation_recall (4), pvcheck (6), verif_mr / expert (7), dpe (8). ' +
        'Example: ["dpvm","dpe"].',
    ),
  power_class: z
    .enum(['P1', 'P2', 'P3', 'P4', 'P5'])
    .optional()
    .describe('Capacity class: P1 0–9 kWp, P2 9–36, P3 36–100, P4 100–250, P5 > 250 kWp.'),
  min_first_seen: z
    .number()
    .int()
    .optional()
    .describe('First year the installation is seen (IGN imagery vintage, or a DPE certificate), lower bound (e.g. 2018). Not a commissioning date.'),
  max_first_seen: z.number().int().optional().describe('Upper bound on first_seen.'),
  on_building: z.boolean().optional().describe('true = on a building roof, false = off building (e.g. canopies).'),
  is_canopy: z.boolean().optional().describe('true = car-park canopy.'),
  has_rnb_id: z.boolean().optional().describe('true = matched to a building of the national register (RNB).'),
  min_frpv_proba: z.number().min(0).max(1).optional().describe('Minimum FRPV model probability (null rows excluded).'),
  min_surface: z.number().optional().describe('Minimum estimated PV area, m².'),
  max_surface: z.number().optional().describe('Maximum estimated PV area, m².'),
  min_tilt: z.number().optional().describe('Minimum estimated tilt from horizontal, degrees.'),
  max_tilt: z.number().optional().describe('Maximum estimated tilt from horizontal, degrees.'),
  min_azimuth: z.number().optional().describe('Minimum azimuth, degrees clockwise from north (180 = south).'),
  max_azimuth: z.number().optional().describe('Maximum azimuth, degrees clockwise from north (180 = south).'),
}

type FilterArgs = {
  dpt?: string
  insee?: string
  min_kwp?: number
  max_kwp?: number
  min_confidence?: number
  validated_only?: boolean
  include_removed?: boolean
  quality_filter?: boolean
  cross_validated?: boolean
  sources_include?: Array<number | string>
  power_class?: string
  min_first_seen?: number
  max_first_seen?: number
  on_building?: boolean
  is_canopy?: boolean
  has_rnb_id?: boolean
  min_frpv_proba?: number
  min_surface?: number
  max_surface?: number
  min_tilt?: number
  max_tilt?: number
  min_azimuth?: number
  max_azimuth?: number
}

function buildDetectionFilterParams(args: FilterArgs): [string, string][] {
  const p: [string, string][] = []
  if (!args.include_removed) p.push(['validated', 'not.is.false'])
  if (args.validated_only) p.push(['validated', 'is.true'])
  if (args.dpt) p.push(['dpt', `eq.${args.dpt}`])
  if (args.insee) p.push(['insee', `eq.${args.insee}`])
  // confidence has 2 decimals: subtract an epsilon so that 0.9 >= 0.9 holds whatever the float
  if (args.min_confidence !== undefined) p.push(['confidence', `gte.${args.min_confidence - 1e-9}`])
  if (args.quality_filter || args.cross_validated) p.push(['n_sources', 'gte.2'])
  const keys = (args.sources_include ?? []).map((s) => resolveSource(s).key)
  if (keys.length) p.push(['sources_list', `cs.{${keys.join(',')}}`])
  if (args.power_class) p.push(['power_class', `eq.${args.power_class}`])
  if (args.on_building !== undefined) p.push(['on_building', `is.${args.on_building}`])
  if (args.is_canopy !== undefined) p.push(['is_canopy', `is.${args.is_canopy}`])
  if (args.has_rnb_id === true) p.push(['rnb_id', 'not.is.null'])
  if (args.has_rnb_id === false) p.push(['rnb_id', 'is.null'])
  const ranges: Array<[string, string, number | undefined]> = [
    ['kwp', 'gte', args.min_kwp], ['kwp', 'lte', args.max_kwp],
    ['frpv_proba', 'gte', args.min_frpv_proba],
    ['surface', 'gte', args.min_surface], ['surface', 'lte', args.max_surface],
    ['tilt', 'gte', args.min_tilt], ['tilt', 'lte', args.max_tilt],
    ['azimuth', 'gte', args.min_azimuth], ['azimuth', 'lte', args.max_azimuth],
    ['first_seen', 'gte', args.min_first_seen], ['first_seen', 'lte', args.max_first_seen],
  ]
  for (const [col, op, v] of ranges) if (v !== undefined) p.push([col, `${op}.${v}`])
  return p
}

// Same filters for the detection_stats RPC (exact aggregates server-side, no row cap).
function statsParams(args: FilterArgs) {
  const unsupported = ['on_building', 'is_canopy', 'has_rnb_id', 'min_frpv_proba', 'min_surface', 'max_surface',
    'min_tilt', 'max_tilt', 'min_azimuth', 'max_azimuth', 'quality_filter', 'cross_validated']
    .filter((k) => (args as Record<string, unknown>)[k] !== undefined && (args as Record<string, unknown>)[k] !== false)
  return {
    unsupported,
    body: {
      dept_codes: args.dpt ? [args.dpt] : null,
      insee_codes: args.insee ? [args.insee] : null,
      first_seen_min: args.min_first_seen ?? null,
      first_seen_max: args.max_first_seen ?? null,
      kwp_min: args.min_kwp ?? null,
      kwp_max: args.max_kwp ?? null,
      confidence_min: args.min_confidence ?? null,
      sources: args.sources_include?.length ? args.sources_include.map((s) => resolveSource(s).key) : null,
      power_classes: args.power_class ? [args.power_class] : null,
      validated_only: args.validated_only ?? false,
      include_removed: args.include_removed ?? false,
    },
  }
}

const DETAIL_SELECT =
  'array_id,insee,dpt,rnb_id,surface,kwp,tilt,azimuth,tilt_method,azimuth_method,on_building,is_canopy,' +
  'sources_list,n_sources,frpv_proba,validated,confidence,pvcheck_score,first_seen,date_comment,power_class,' +
  'centroid_lon,centroid_lat'

// --- MCP server -----------------------------------------------------------

export const mcp = new McpServer({
  name: 'deeppvmapper',
  version: '0.3.1',
  schemaAdapter: (schema) => z.toJSONSchema(schema as z.ZodType),
})

mcp.tool('get_release_info', {
  description:
    'Version and headline figures of the registry release served by this API (row counts, capacity, measured ' +
    'precision, licence, documentation links, source codes). Use it to cite the data or check which release ' +
    'an answer is based on.',
  inputSchema: z.strictObject({}),
  handler: async () => {
    try {
      return textContent(await callRpc('release_info', {}))
    } catch (err) {
      return errorContent(err)
    }
  },
})

mcp.tool('get_data_quality_reference', {
  description:
    'Documented data-quality characteristics of the registry: measured precision (overall, by number of ' +
    'sources, by confidence threshold), what the confidence column means, which fields are estimates, the ' +
    'source registry, and licensing/liability terms. Call this before advising how much to trust a result for ' +
    'a specific use case — pair it with the quality_summary attached to search / aggregate results.',
  inputSchema: z.strictObject({}),
  handler: () =>
    textContent({
      release: RELEASE,
      scope: 'PV installations on buildings and car-park canopies in mainland France (96 départements). ' +
        'Ground-mounted plants are kept as removed records (validated = false).',
      default_view: 'validated is not false (1,333,544 records, 13.69 GWp). Every tool uses it unless include_removed = true.',
      measured_precision: {
        protocol: '1,600 records annotated blind (stratified sample, weighted back to the default view).',
        default_view: '77% of records [74–80%], 87% of the capacity',
        validated_records: '97%',
        seen_by_2plus_sources: '95%',
        seen_by_1_source: '64% (DPVM only 62%, FRPV only 76%)',
        confidence_ge_0_5: '87% precision, keeps 84% of records and 92% of capacity',
        confidence_ge_0_9: '95% precision, keeps 55% of records and 77% of capacity',
      },
      confidence: {
        meaning: 'Probability that the record is real PV.',
        values: '1 = validated (human check, PV Check votes, expert, DPE certificate); 0 = removed; otherwise an ' +
          'isotonic-calibrated model score between 0.01 and 0.99, stored with 2 decimals.',
        main_drivers: 'Higher with several sources, a DPE certificate, a south orientation, a building match; ' +
          'lower for north-facing, off-building or undated records.',
        how_to_use: 'Filter with min_confidence (0.5 or 0.9), or sum confidence over a set to get the expected ' +
          'number of real installations (expected_real_pv_* in quality summaries, expected_true in stats).',
      },
      recall: 'Not exhaustive: some installations are missing, particularly small or recent ones and areas with ' +
        'older imagery. A missing record is not evidence of absence.',
      estimated_fields: ['surface', 'kwp', 'tilt', 'azimuth', 'frpv_proba', 'confidence', 'power_class'],
      observed_fields: ['array_id', 'geometry', 'first_seen', 'date_comment', 'sources_list', 'validated', 'insee', 'dpt', 'rnb_id'],
      dating: 'first_seen = first IGN imagery year (since 2005) on which the installation is visible: the ' +
        'installation happened between the previous vintage and that one. Not a commissioning date.',
      sources_meaning: SOURCES_MEANING,
      source_encoding: Object.fromEntries(SOURCE_CATALOG.map((s) => [s.key, `${s.code} — ${s.name}: ${s.origin}`])),
      license: 'Open Database License (ODbL 1.0) since release 2027.01 (the database includes OpenStreetMap data); ' +
        'attribution "OpenPVMapper — DeepPVMapper (https://deeppvmapper.fr), © OpenStreetMap contributors".',
      suitable_for: [
        'Research, statistics and trends at commune, département or national scale',
        'Screening and prioritisation where some missing or false records are tolerable',
        'Building-level look-ups, with the confidence score as a guide',
      ],
      use_with_caution_for: [
        'Site-specific commercial, regulatory, financial or operational decisions without independent checks',
        'Exhaustive-inventory claims',
        'Precise capacity of a single installation (kwp is an estimate)',
      ],
      documentation: 'https://deeppvmapper.fr/content/data-documentation.html',
    }),
})

const CapacityStatsSchema = z.strictObject({
  dpt: z.string().optional().describe('French département code, e.g. "33". Omit for all départements.'),
  top_n: z.number().int().positive().max(96).optional()
    .describe('If set and dpt is omitted, return only the top N départements by capacity.'),
})

mcp.tool('get_department_capacity_stats', {
  description:
    'Capacity (total kWp), record counts and national rank per département (default view, no other filter). ' +
    'For filtered figures (confidence, sources, years, commune…) use get_detection_stats. ' + DATA_QUALITY_NOTE,
  inputSchema: CapacityStatsSchema,
  handler: async (args: z.infer<typeof CapacityStatsSchema>) => {
    try {
      const rows = (await callRpc('dept_capacity_stats', {})) as Array<{
        dpt: string; n_systems: number; total_kwp: number; rank_by_capacity: number
      }>
      let result = rows
      if (args.dpt) result = rows.filter((r) => r.dpt === args.dpt)
      else if (args.top_n) result = [...rows].sort((a, b) => a.rank_by_capacity - b.rank_by_capacity).slice(0, args.top_n)
      return textContent(result)
    } catch (err) {
      return errorContent(err)
    }
  },
})

const YearlyStatsSchema = z.strictObject({
  dpt: z.string().optional().describe('French département code, e.g. "33". Omit for all départements.'),
})

mcp.tool('get_department_yearly_stats', {
  description:
    'Records and capacity per département and per first_seen year (first IGN imagery year on which the ' +
    'installation is visible). For a cumulative curve, or a commune, or a confidence threshold, use ' +
    'get_capacity_curve. ' + DATA_QUALITY_NOTE,
  inputSchema: YearlyStatsSchema,
  handler: async (args: z.infer<typeof YearlyStatsSchema>) => {
    try {
      const rows = (await callRpc('dept_yearly_stats', {})) as Array<Record<string, unknown>>
      return textContent(args.dpt ? rows.filter((r) => r.dpt === args.dpt) : rows)
    } catch (err) {
      return errorContent(err)
    }
  },
})

const CurveSchema = z.strictObject({
  dpt: z.string().optional().describe('Département code. Omit for France (slower).'),
  insee: z.string().optional().describe('INSEE commune code.'),
  min_confidence: z.number().min(0).max(1).optional().describe('Keep only records with confidence >= this.'),
})

mcp.tool('get_capacity_curve', {
  description:
    'Deployment curve: records and MWp per first_seen year, with cumulative totals, for France, a ' +
    'département or a commune, optionally above a confidence threshold. IGN vintages come every ~3 years per ' +
    'département, so years without a vintage are absent and a year groups everything installed since the ' +
    'previous vintage. ' + DATA_QUALITY_NOTE,
  inputSchema: CurveSchema,
  handler: async (args: z.infer<typeof CurveSchema>) => {
    try {
      const rows = await callRpc('yearly_cumulative', {
        dept_codes: args.dpt ? [args.dpt] : null,
        insee_codes: args.insee ? [args.insee] : null,
        confidence_min: args.min_confidence ?? null,
      })
      return textContent({ scope: args.insee ?? args.dpt ?? 'France', per_year: rows })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const StatsSchema = z.strictObject({
  ...DetectionFilterFields,
  group_by: z
    .enum(['dpt', 'insee', 'first_seen', 'power_class', 'source', 'validated', 'confidence_band', 'tilt_method',
      'on_building', 'is_canopy'])
    .optional()
    .describe(
      'One row per value of this field (source: per source name, overlapping; confidence_band: 0-0.2, 0.2-0.5, ' +
        '0.5-0.9, 0.9-1). Omit for totals.',
    ),
})

mcp.tool('get_detection_stats', {
  description:
    'Exact aggregates computed server-side (no row cap): number of records, kWp / MWp, number validated, mean ' +
    'confidence and expected number (and MWp) of real installations, median first_seen — in total or grouped ' +
    'by département, commune, year, capacity class, source, confidence band… with the usual filters. The best ' +
    'tool for "how much / how many" questions. Fast for a département or a commune; national queries take a ' +
    'few seconds. Examples: capacity per commune in Rhône -> dpt="69", group_by="insee"; installations since ' +
    '2020 in Lille confirmed by a DPE -> insee="59350", min_first_seen=2020, sources_include=["dpe"]. ' +
    DATA_QUALITY_NOTE,
  inputSchema: StatsSchema,
  handler: async (args: z.infer<typeof StatsSchema>) => {
    try {
      const { unsupported, body } = statsParams(args)
      if (unsupported.length) {
        throw new Error(
          `get_detection_stats does not support: ${unsupported.join(', ')}. Use aggregate_detection_capacity ` +
            'or count_detections for those filters.',
        )
      }
      const rows = await callRpc('detection_stats', { group_by: args.group_by ?? null, ...body })
      return textContent({
        rows,
        fields: 'n = records; kwp / mwp = estimated capacity; n_validated; mean_confidence; expected_true / ' +
          'expected_true_mwp = sum of confidence (expected real PV); first_seen_median.',
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const SearchDetectionsSchema = z.strictObject({
  ...DetectionFilterFields,
  order_by: z.enum(['kwp_desc', 'confidence_asc', 'confidence_desc', 'first_seen']).optional()
    .describe('Sort order (default: by id).'),
  limit: z.number().int().positive().max(200).optional().default(20).describe('Maximum number of records (max 200).'),
})

const ORDER: Record<string, string> = {
  kwp_desc: 'kwp.desc.nullslast',
  confidence_asc: 'confidence.asc',
  confidence_desc: 'confidence.desc',
  first_seen: 'first_seen.asc.nullslast',
}

mcp.tool('search_detections', {
  description:
    'List individual installation records matching filters (place, capacity, confidence, sources, year, ' +
    'orientation…), with a quality_summary of the returned sample. For aggregates use get_detection_stats; ' +
    'for a map area use get_detections_in_bbox; around a point use get_detections_near. ' + DATA_QUALITY_NOTE,
  inputSchema: SearchDetectionsSchema,
  handler: async (args: z.infer<typeof SearchDetectionsSchema>) => {
    try {
      const params: [string, string][] = [
        ['select', DETAIL_SELECT],
        ['limit', String(args.limit)],
        ...buildDetectionFilterParams(args),
      ]
      if (args.order_by) params.push(['order', ORDER[args.order_by]])
      const rows = (await callRest('detections', params)) as QualityRow[]
      return textContent({ results: rows, quality_summary: computeQualitySummary(rows) })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const AggregateSchema = z.strictObject({
  ...DetectionFilterFields,
  max_rows: z.number().int().positive().max(20000).optional().default(5000)
    .describe('Cap on the rows fetched to sum capacity; if exceeded, total_kwp is a lower bound (truncated = true).'),
})

mcp.tool('aggregate_detection_capacity', {
  description:
    'Total estimated capacity (kWp) and count of records matching any combination of filters, including ' +
    'those get_detection_stats does not support (tilt, azimuth, surface, RNB match, canopy…), plus a ' +
    'quality_summary. Sums up to max_rows rows: prefer get_detection_stats when its filters suffice (exact, ' +
    'no cap). ' + DATA_QUALITY_NOTE,
  inputSchema: AggregateSchema,
  handler: async (args: z.infer<typeof AggregateSchema>) => {
    try {
      const params: [string, string][] = [
        ['select', 'kwp,n_sources,validated,confidence'],
        ...buildDetectionFilterParams(args),
      ]
      const { rows, totalCount } = await callRestWithCount('detections', params, args.max_rows - 1)
      const typed = rows as QualityRow[]
      const total_kwp = typed.reduce((s, r) => s + (typeof r.kwp === 'number' ? r.kwp : 0), 0)
      const truncated = totalCount !== null && totalCount > rows.length
      return textContent({
        matched_count: totalCount ?? rows.length,
        summed_over_rows: rows.length,
        total_kwp: Math.round(total_kwp * 100) / 100,
        truncated,
        note: truncated
          ? `Only the first ${rows.length} of ${totalCount} matching records were summed; total_kwp is a lower ` +
            'bound. Narrow the filters or use get_detection_stats.'
          : undefined,
        quality_summary: computeQualitySummary(typed),
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const BboxSchema = z.strictObject({
  min_lon: z.number(),
  min_lat: z.number(),
  max_lon: z.number(),
  max_lat: z.number(),
  max_count: z.number().int().positive().max(500).optional().default(100)
    .describe('Maximum number of records to return (max 500).'),
})

mcp.tool('get_detections_in_bbox', {
  description:
    'Installation records with their footprint geometry within a bounding box (WGS84 lon/lat), default view. ' +
    'For a small map area. ' + DATA_QUALITY_NOTE,
  inputSchema: BboxSchema,
  handler: async (args: z.infer<typeof BboxSchema>) => {
    try {
      return textContent(await callRpc('get_detections_bbox', { ...args }))
    } catch (err) {
      return errorContent(err)
    }
  },
})

const NearSchema = z.strictObject({
  lat: z.number().min(41).max(52).describe('Latitude (WGS84).'),
  lon: z.number().min(-6).max(10).describe('Longitude (WGS84).'),
  radius_m: z.number().positive().max(5000).optional().default(100).describe('Search radius in metres (max 5000).'),
  max_count: z.number().int().positive().max(200).optional().default(20).describe('Maximum number of records.'),
})

mcp.tool('get_detections_near', {
  description:
    'Installations closest to a point (e.g. an address the user geocoded), with their distance in metres, ' +
    'nearest first. Answers "is there PV on this building / around here?". A missing record does not prove ' +
    'there are no panels. ' + DATA_QUALITY_NOTE,
  inputSchema: NearSchema,
  handler: async (args: z.infer<typeof NearSchema>) => {
    try {
      return textContent(await callRpc('get_detections_near', { ...args }))
    } catch (err) {
      return errorContent(err)
    }
  },
})

const RnbSchema = z.strictObject({
  rnb_ids: z.array(z.string()).min(1).max(1000).describe('RNB building identifiers, e.g. ["AD64KPV8D6Y7"].'),
})

mcp.tool('get_detections_by_rnb', {
  description:
    'Installations on given buildings of the national building register (RNB ids, https://rnb.beta.gouv.fr). ' +
    '95% of the records are linked to an RNB building. ' + DATA_QUALITY_NOTE,
  inputSchema: RnbSchema,
  handler: async (args: z.infer<typeof RnbSchema>) => {
    try {
      return textContent(await callRpc('get_detections_by_rnb', { rnb_ids: args.rnb_ids }))
    } catch (err) {
      return errorContent(err)
    }
  },
})

const CommunityActivitySchema = z.strictObject({
  recent_limit: z
    .number()
    .int()
    .positive()
    .max(50)
    .optional()
    .default(15)
    .describe('How many of the most recent pending contributions to list.'),
})

mcp.tool('get_community_activity', {
  description:
    'Get a snapshot of ongoing community contribution activity on the map: how many corrections ' +
    'are currently pending moderation, their breakdown by action type (add / modify / delete), and ' +
    'the most recent submissions (timestamp, action, target). Submitted free-text comments are ' +
    'intentionally excluded from this tool. This reflects unmoderated, unverified user activity, ' +
    'not the registry itself \u2014 do not present it as confirmed detection data.',
  inputSchema: CommunityActivitySchema,
  handler: async (args: z.infer<typeof CommunityActivitySchema>) => {
    try {
      const { rows: actionRows, totalCount } = await callRestWithCount(
        'annotations_pending_public',
        [['select', 'action']],
        4999,
      )
      const byAction: Record<string, number> = {}
      for (const r of actionRows as Array<{ action?: string }>) {
        const a = r.action ?? 'unknown'
        byAction[a] = (byAction[a] ?? 0) + 1
      }
      const recent = await callRest('annotations_pending_public', [
        ['select', 'created_at,action,target_id'],
        ['order', 'created_at.desc'],
        ['limit', String(args.recent_limit)],
      ])
      return textContent({
        n_pending_total: totalCount ?? actionRows.length,
        by_action: byAction,
        recent,
        note: 'Unmoderated, unverified community submissions \u2014 not yet reflected in the registry.',
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

// Approximate centroid of a GeoJSON Polygon's outer ring \u2014 fine at
// rooftop scale, where a simple vertex average and the true area centroid
// differ by a negligible amount.
function polygonCentroid(geometry: unknown): { lon: number; lat: number } | null {
  if (
    typeof geometry !== 'object' ||
    geometry === null ||
    (geometry as { type?: string }).type !== 'Polygon'
  ) {
    return null
  }
  const coords = (geometry as { coordinates?: unknown }).coordinates
  if (!Array.isArray(coords) || !Array.isArray(coords[0])) return null
  const ring = coords[0] as Array<[number, number]>
  if (ring.length === 0) return null
  let sumLon = 0
  let sumLat = 0
  for (const [lon, lat] of ring) {
    sumLon += lon
    sumLat += lat
  }
  return { lon: sumLon / ring.length, lat: sumLat / ring.length }
}

const CommunityAreaSchema = z
  .object({
    dpt: z
      .string()
      .optional()
      .describe(
        'Filter pending edits/deletions of EXISTING detections (action=modify or delete) to this ' +
          'département. Does not apply to proposed new additions (action=add), which have no ' +
          'département recorded on the pending item itself \u2014 use the bbox parameters for those.',
      ),
    min_lon: z.number().optional(),
    min_lat: z.number().optional(),
    max_lon: z.number().optional(),
    max_lat: z.number().optional(),
    scan_limit: z
      .number()
      .int()
      .positive()
      .max(2000)
      .optional()
      .default(500)
      .describe(
        'How many recent proposed additions (action=add) to scan for a bbox match. Only relevant ' +
          'when all four bbox parameters are given \u2014 there is no server-side spatial index on ' +
          'pending items, so matching is done by fetching this many of the most recent ones and ' +
          'checking their centroid against the box.',
      ),
    recent_limit: z
      .number()
      .int()
      .positive()
      .max(100)
      .optional()
      .default(30)
      .describe('Maximum number of matching items to return per category.'),
  })
  .refine(
    (a) =>
      (a.dpt !== undefined) ||
      (a.min_lon !== undefined && a.min_lat !== undefined && a.max_lon !== undefined && a.max_lat !== undefined),
    { message: 'Provide either dpt, or all four of min_lon/min_lat/max_lon/max_lat.' },
  )

mcp.tool('get_community_activity_in_area', {
  description:
    'Find pending, unmoderated community contributions relevant to a specific area, to answer ' +
    '"has anyone flagged anything here that is not in the registry yet?" Two independent filters: ' +
    'dpt finds pending edits/deletions (action=modify/delete) targeting existing detections in that ' +
    'département; a full bounding box (min_lon/min_lat/max_lon/max_lat) finds pending new additions ' +
    '(action=add) whose proposed footprint centroid falls inside it. Combine with ' +
    'get_department_capacity_stats / search_detections / get_detections_in_bbox for the confirmed ' +
    'registry picture, and present this separately and clearly as unverified, pending community ' +
    'input \u2014 not confirmed detection data. Free-text comments are never included.',
  inputSchema: CommunityAreaSchema,
  handler: async (args: z.infer<typeof CommunityAreaSchema>) => {
    try {
      const result: {
        pending_edits_or_deletions?: unknown
        pending_new_additions?: unknown
      } = {}

      if (args.dpt) {
        const rows = await callRest('annotations_pending_public', [
          ['select', 'created_at,action,target_id,target_dpt,target_insee'],
          ['action', 'in.(modify,delete)'],
          ['target_dpt', `eq.${args.dpt}`],
          ['limit', String(args.recent_limit)],
        ])
        result.pending_edits_or_deletions = rows
      }

      if (
        args.min_lon !== undefined &&
        args.min_lat !== undefined &&
        args.max_lon !== undefined &&
        args.max_lat !== undefined
      ) {
        const candidates = (await callRest('annotations_pending_public', [
          ['select', 'created_at,action,geometry'],
          ['action', 'eq.add'],
          ['limit', String(args.scan_limit)],
        ])) as Array<{ created_at: string; action: string; geometry: unknown }>

        const matches = []
        for (const c of candidates) {
          const centroid = polygonCentroid(c.geometry)
          if (
            centroid &&
            centroid.lon >= args.min_lon &&
            centroid.lon <= args.max_lon &&
            centroid.lat >= args.min_lat &&
            centroid.lat <= args.max_lat
          ) {
            matches.push({ created_at: c.created_at, action: c.action, geometry: c.geometry })
            if (matches.length >= args.recent_limit) break
          }
        }
        result.pending_new_additions = matches
      }

      return textContent({
        ...result,
        note:
          'Unmoderated, unverified community submissions \u2014 not yet reflected in the registry. ' +
          'Comments submitted with these items are intentionally excluded.',
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})


// --- Counting helpers & overview tools --------------------------------------

// Exact match count via PostgREST `Prefer: count=exact`, fetching a single row only.
async function countDetections(filters: [string, string][]): Promise<number | null> {
  const { totalCount } = await callRestWithCount('detections', [['select', 'array_id'], ...filters], 0)
  return totalCount
}

const DEFAULT_VIEW: [string, string] = ['validated', 'not.is.false']

const CountSchema = z.strictObject({
  ...DetectionFilterFields,
  breakdown_rnb_id: z.boolean().optional().default(false)
    .describe('If true, also return how many matching records do / do not have an rnb_id.'),
})

mcp.tool('count_detections', {
  description:
    'Exact count of records matching any combination of filters, without downloading rows. Use it for ' +
    '"how many …" questions, e.g. "how many installations have an RNB id?" -> has_rnb_id=true; "how many ' +
    'are seen by 2+ sources?" -> quality_filter=true; "how many are confirmed by a DPE?" -> ' +
    'sources_include=["dpe"]. Returns the count, the default-view total and the percentage. Fast for a ' +
    'département; national counts take a few seconds. ' + DATA_QUALITY_NOTE,
  inputSchema: CountSchema,
  handler: async (args: z.infer<typeof CountSchema>) => {
    try {
      const filters = buildDetectionFilterParams(args)
      const { has_rnb_id: _ignored, ...withoutRnb } = args
      const baseFilters = buildDetectionFilterParams(withoutRnb)
      const [matched, total, withRnb, withoutRnbCount] = await Promise.all([
        countDetections(filters),
        countDetections([DEFAULT_VIEW]),
        args.breakdown_rnb_id ? countDetections([...baseFilters, ['rnb_id', 'not.is.null']]) : null,
        args.breakdown_rnb_id ? countDetections([...baseFilters, ['rnb_id', 'is.null']]) : null,
      ])
      return textContent({
        matched_count: matched,
        default_view_total: total,
        pct_of_default_view: pct(matched, total),
        ...(args.breakdown_rnb_id
          ? { rnb_id_breakdown: { with_rnb_id: withRnb, without_rnb_id: withoutRnbCount,
              pct_with_rnb_id: pct(withRnb, (withRnb ?? 0) + (withoutRnbCount ?? 0)) } }
          : {}),
        filters_applied: filters.map(([k, v]) => `${k}=${v}`),
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const SourceBreakdownSchema = z.strictObject({
  dpt: z.string().optional().describe('French département code, e.g. "33". Omit for all of France.'),
})

mcp.tool('get_source_breakdown', {
  description:
    'Records and capacity per source (DeepPVMapper, FRPV, OSM, DPE, PV Check, expert check, manual ' +
    'correction, recall campaign), for a département or France, with how many are seen by 2+ sources. A ' +
    'record can carry several sources, so per-source figures overlap. ' + DATA_QUALITY_NOTE,
  inputSchema: SourceBreakdownSchema,
  handler: async (args: z.infer<typeof SourceBreakdownSchema>) => {
    try {
      const dept_codes = args.dpt ? [args.dpt] : null
      const [bySource, totals, multi] = await Promise.all([
        callRpc('detection_stats', { group_by: 'source', dept_codes }) as Promise<Array<Record<string, unknown>>>,
        callRpc('detection_stats', { dept_codes }) as Promise<Array<Record<string, number>>>,
        countDetections([DEFAULT_VIEW, ['n_sources', 'gte.2'], ...(args.dpt ? [['dpt', `eq.${args.dpt}`] as [string, string]] : [])]),
      ])
      const total = totals[0]?.n ?? null
      return textContent({
        scope: args.dpt ? `département ${args.dpt}` : 'France (all départements)',
        total_records: total,
        seen_by_2plus_sources: { count: multi, pct: pct(multi, total) },
        by_source: bySource.map((r) => {
          const s = SOURCE_CATALOG.find((x) => x.key === r.key)
          return { source: r.key, code: s?.code ?? null, name: s?.name ?? null, records: r.n, mwp: r.mwp,
            pct_of_records: pct(r.n as number, total), mean_confidence: r.mean_confidence }
        }),
        note: 'Per-source figures overlap: a record in ["dpvm","frpv"] is counted under both.',
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const DetectionDetailsSchema = z.strictObject({
  id: z.union([z.string(), z.number()])
    .describe('Identifier of the installation (`array_id`, e.g. "gen_e83959b47748ed78" or "296309.0").'),
})

mcp.tool('get_detection_details', {
  description:
    'Full record of one installation by array_id, removed ones included: characteristics (surface, kWp, ' +
    'tilt, azimuth — estimates — and how tilt was obtained), first_seen and how it was dated, sources with ' +
    'their names, validation status, confidence, PV Check score, RNB building, location and footprint. ' +
    'Ids of release 2026.07 that were split or merged have new ids (see id_table.parquet in the release). ' +
    DATA_QUALITY_NOTE,
  inputSchema: DetectionDetailsSchema,
  handler: async (args: z.infer<typeof DetectionDetailsSchema>) => {
    try {
      const id = String(args.id)
      const feats = (await callRpc('get_detection', { array_ids: [id] })) as Array<{
        geometry: unknown; properties: Record<string, unknown>
      }>
      if (feats.length === 0) return textContent({ found: false, id })
      const p = feats[0].properties
      return textContent({
        found: true,
        ...p,
        status: p.validated === true ? 'validated' : p.validated === false ? 'removed (not in the default view)' : 'not reviewed',
        sources_decoded: decodeSourceNames(p.sources_list),
        geometry: feats[0].geometry,
        map: `https://deeppvmapper.fr/content/data.html?insee=${p.insee}`,
        note: 'kwp, surface, tilt and azimuth are estimates; confidence is the probability that it is real PV.',
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const DepartmentProfileSchema = z.strictObject({
  dpt: z.string().describe('French département code, e.g. "33".'),
})

mcp.tool('get_department_profile', {
  description:
    'One-call profile of a département: capacity and national rank, totals with validated share, mean ' +
    'confidence and expected real installations, deployment curve by first_seen year, source mix, capacity ' +
    'classes and confidence bands. ' + DATA_QUALITY_NOTE,
  inputSchema: DepartmentProfileSchema,
  handler: async (args: z.infer<typeof DepartmentProfileSchema>) => {
    try {
      const dept_codes = [args.dpt]
      const [capacity, totals, curve, bySource, byClass, byBand, withRnb] = await Promise.all([
        callRpc('dept_capacity_stats', {}) as Promise<Array<Record<string, unknown>>>,
        callRpc('detection_stats', { dept_codes }),
        callRpc('yearly_cumulative', { dept_codes }),
        callRpc('detection_stats', { group_by: 'source', dept_codes }),
        callRpc('detection_stats', { group_by: 'power_class', dept_codes }),
        callRpc('detection_stats', { group_by: 'confidence_band', dept_codes }),
        countDetections([DEFAULT_VIEW, ['dpt', `eq.${args.dpt}`], ['rnb_id', 'not.is.null']]),
      ])
      const t = (totals as Array<Record<string, number>>)[0]
      return textContent({
        dpt: args.dpt,
        capacity_and_rank: capacity.find((r) => r.dpt === args.dpt) ?? null,
        totals: t,
        with_rnb_id: { count: withRnb, pct: pct(withRnb, t?.n ?? null) },
        deployment_curve: curve,
        by_source: bySource,
        by_power_class: byClass,
        by_confidence_band: byBand,
        note: 'first_seen years are IGN imagery vintages (or DPE dates), not commissioning dates. Per-source ' +
          'figures overlap.',
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const FieldCoverageSchema = z.strictObject({
  dpt: z.string().optional().describe('French département code. Omit for all of France.'),
})

mcp.tool('get_field_coverage', {
  description:
    'Completeness report: for each optional field (rnb_id, first_seen, frpv_proba, pvcheck_score, tilt from ' +
    'LiDAR, validated), how many records have it and what percentage, for France or a département. Null ' +
    'means "not available", never 0. ' + DATA_QUALITY_NOTE,
  inputSchema: FieldCoverageSchema,
  handler: async (args: z.infer<typeof FieldCoverageSchema>) => {
    try {
      const base: [string, string][] = [DEFAULT_VIEW, ...(args.dpt ? [['dpt', `eq.${args.dpt}`] as [string, string]] : [])]
      const nn = (f: string): [string, string][] => [...base, [f, 'not.is.null']]
      const [total, rnb, fs, frpv, pvc, lidar, val] = await Promise.all([
        countDetections(base),
        countDetections(nn('rnb_id')),
        countDetections(nn('first_seen')),
        countDetections(nn('frpv_proba')),
        countDetections(nn('pvcheck_score')),
        countDetections([...base, ['tilt_method', 'eq.lidar']]),
        countDetections([...base, ['validated', 'is.true']]),
      ])
      const row = (field: string, n: number | null, meaning: string) =>
        ({ field, filled: n, missing: n === null || total === null ? null : total - n, pct_filled: pct(n, total), meaning })
      return textContent({
        scope: args.dpt ? `département ${args.dpt}` : 'France (all départements)',
        total_records: total,
        fields: [
          row('rnb_id', rnb, 'Matched to a building of the national register (RNB).'),
          row('first_seen', fs, 'Dated (first year seen); null = could not be dated.'),
          row('frpv_proba', frpv, 'FRPV model probability available (null = not in FRPV, not 0).'),
          row('pvcheck_score', pvc, 'Voted on in PV Check.'),
          row('tilt_method = lidar', lidar, 'Tilt and azimuth measured from IGN LiDAR HD (otherwise estimated).'),
          row('validated = true', val, 'Validated by a human or an energy certificate (confidence 1).'),
        ],
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

const DEFAULT_BINS: Record<string, number[]> = {
  kwp: [0, 3, 6, 9, 36, 100, 250, 1000],
  surface: [0, 20, 40, 60, 100, 250, 1000],
  tilt: [0, 10, 20, 30, 40, 50, 90],
  azimuth: [0, 45, 90, 135, 180, 225, 270, 315, 360],
  confidence: [0, 0.2, 0.5, 0.9, 1],
}

const FieldDistributionSchema = z.strictObject({
  field: z.enum(['kwp', 'surface', 'tilt', 'azimuth', 'confidence', 'first_seen']).describe('Field to describe.'),
  dpt: z.string().optional().describe('French département code. Omit for all of France (slower).'),
  bin_edges: z.array(z.number()).min(2).max(25).optional()
    .describe('Custom ascending bin edges; each bin is [edge_i, edge_i+1), the last one closed. Ignored for first_seen.'),
  quality_filter: z.boolean().optional().default(false).describe('If true, only records seen by 2+ sources.'),
  min_confidence: z.number().min(0).max(1).optional().describe('Only records with confidence >= this.'),
})

mcp.tool('get_field_distribution', {
  description:
    'Histogram of a field (kwp, surface, tilt, azimuth, confidence, first_seen) with exact counts per bin, ' +
    'for France or a département. kwp, surface, tilt and azimuth are estimates; first_seen is counted per ' +
    'year. ' + DATA_QUALITY_NOTE,
  inputSchema: FieldDistributionSchema,
  handler: async (args: z.infer<typeof FieldDistributionSchema>) => {
    try {
      const base: [string, string][] = [DEFAULT_VIEW]
      if (args.dpt) base.push(['dpt', `eq.${args.dpt}`])
      if (args.quality_filter) base.push(['n_sources', 'gte.2'])
      if (args.min_confidence !== undefined) base.push(['confidence', `gte.${args.min_confidence - 1e-9}`])

      if (args.field === 'first_seen') {
        const rows = (await callRpc('detection_stats', {
          group_by: 'first_seen', dept_codes: args.dpt ? [args.dpt] : null,
          confidence_min: args.min_confidence ?? null,
        })) as Array<Record<string, unknown>>
        const total = rows.reduce((s, r) => s + (r.n as number), 0)
        return textContent({
          field: 'first_seen',
          scope: args.dpt ? `département ${args.dpt}` : 'France',
          per_year: rows.map((r) => ({ year: r.key, count: r.n, mwp: r.mwp, pct: pct(r.n as number, total) })),
          note: 'Years are IGN vintages (or DPE dates), not commissioning dates; key null = not dated. ' +
            (args.quality_filter ? 'quality_filter is not applied to first_seen.' : ''),
        })
      }

      const edges = args.bin_edges ?? DEFAULT_BINS[args.field]
      const eps = args.field === 'confidence' ? 1e-9 : 0
      const bins = edges.slice(0, -1).map((lo, i) => ({ lo, hi: edges[i + 1], last: i === edges.length - 2 }))
      const [total, ...counts] = await Promise.all([
        countDetections(base),
        ...bins.map((b) => countDetections([
          ...base,
          [args.field, `gte.${b.lo - eps}`],
          [args.field, `${b.last ? 'lte' : 'lt'}.${b.last ? b.hi + eps : b.hi - eps}`],
        ])),
      ])
      const binned = counts.reduce<number>((s, c) => s + (c ?? 0), 0)
      return textContent({
        field: args.field,
        scope: args.dpt ? `département ${args.dpt}` : 'France',
        total_records: total,
        bins: bins.map((b, i) => ({
          range: `${b.lo} to ${b.hi}${b.last ? ' (inclusive)' : ' (exclusive)'}`,
          count: counts[i],
          pct: pct(counts[i], total),
        })),
        outside_bins_or_null: total === null ? null : total - binned,
      })
    } catch (err) {
      return errorContent(err)
    }
  },
})

mcp.tool('get_field_reference', {
  description:
    'Field-by-field documentation of an installation record: type, unit, whether it is observed or estimated, ' +
    'how to read it, and which tool filters or reports it. Call it when the user asks what a field means.',
  inputSchema: z.strictObject({}),
  handler: () =>
    textContent({
      release: RELEASE,
      fields: {
        array_id: { type: 'string', meaning: 'Stable identifier of the installation (one per roof plane). Quote it when reporting an issue. Ids of 2026.07 that were split or merged changed: see id_table.parquet in the release.', tools: ['get_detection_details'] },
        geometry: { type: 'MultiPolygon, EPSG:4326', meaning: 'Footprint of the PV array (not of the building).', tools: ['get_detections_in_bbox', 'get_detection_details'] },
        insee: { type: 'string', meaning: 'INSEE commune code.', filters: ['insee'] },
        dpt: { type: 'string', meaning: 'Département code.', filters: ['dpt'] },
        rnb_id: { type: 'string, nullable', meaning: 'Building of the national register (RNB) the installation sits on.', filters: ['has_rnb_id'], tools: ['get_detections_by_rnb'] },
        surface: { type: 'float, m²', kind: 'estimate', meaning: 'Area of the PV array.', filters: ['min_surface', 'max_surface'] },
        kwp: { type: 'float, kWp', kind: 'estimate', meaning: 'Estimated installed DC capacity.', filters: ['min_kwp', 'max_kwp'] },
        tilt: { type: 'float, degrees', kind: 'estimate', meaning: 'Panel tilt from horizontal.', filters: ['min_tilt', 'max_tilt'] },
        azimuth: { type: 'float, degrees', kind: 'estimate', meaning: 'Orientation clockwise from north (180 = south); null for flat arrays.', filters: ['min_azimuth', 'max_azimuth'] },
        tilt_method: { type: 'string', meaning: 'How tilt was obtained: lidar (IGN LiDAR HD), correl (photogrammetric surface model), or a median fallback.' },
        on_building: { type: 'boolean', meaning: 'On a building (BD TOPO, else RNB).', filters: ['on_building'] },
        is_canopy: { type: 'boolean', meaning: 'Car-park (or other) canopy; one record per car park or cluster.', filters: ['is_canopy'] },
        sources_list: { type: 'string[]', meaning: 'Sources containing the installation: ' + SOURCE_KEYS.join(', ') + '.', filters: ['sources_include', 'quality_filter'], tools: ['get_source_breakdown', 'get_source_reference'] },
        sources: { type: 'string', meaning: 'Same as sources_list, as codes ("0,1,8"), kept for compatibility.' },
        n_sources: { type: 'integer', meaning: 'Number of sources; 2+ = 95% measured precision.', filters: ['quality_filter'] },
        frpv_proba: { type: 'float [0,1], nullable', kind: 'estimate', meaning: 'FRPV model probability; null = not in FRPV.', filters: ['min_frpv_proba'] },
        validated: { type: 'boolean, nullable', meaning: 'true = confirmed (human, PV Check, expert, DPE); false = removed (ground plant, false positive, duplicate — excluded from the default view); null = not reviewed.', filters: ['validated_only', 'include_removed'] },
        confidence: { type: 'float [0,1], 2 decimals', kind: 'calibrated estimate', meaning: 'Probability that the record is real PV: 1 validated, 0 removed, otherwise a calibrated model score.', filters: ['min_confidence'], tools: ['get_detection_stats (expected_true)'] },
        pvcheck_score: { type: 'float [-1,1], nullable', meaning: 'PV Check vote balance: (confirm − reject) / (votes + 1).' },
        first_seen: { type: 'integer year, nullable', meaning: 'First year the installation is seen (IGN imagery vintage since 2005, or a DPE certificate). Installed between the previous vintage and this one. Not a commissioning date.', filters: ['min_first_seen', 'max_first_seen'], tools: ['get_capacity_curve'] },
        date_comment: { type: 'string', meaning: 'How first_seen was obtained: dated, inconsistent, present_at_floor (already on the oldest image), anchor_absent, insufficient; + ",dpe" / ",manual".' },
        power_class: { type: 'string', meaning: 'P1 0–9 kWp, P2 9–36, P3 36–100, P4 100–250, P5 > 250.', filters: ['power_class'] },
        centroid_lon: { type: 'float', meaning: 'Longitude of the footprint centroid (WGS84).' },
        centroid_lat: { type: 'float', meaning: 'Latitude of the footprint centroid (WGS84).' },
      },
      default_view: 'Every tool returns validated is not false unless include_removed = true.',
    }),
})

const SourceReferenceSchema = z.strictObject({
  source: z.string().optional()
    .describe('A source name, alias or code (e.g. "frpv", "OpenStreetMap", "dpe", "3"). Omit to list all.'),
})

mcp.tool('get_source_reference', {
  description:
    'Explain the sources behind the `sources_list` field: for each source, its key, code, name, aliases and ' +
    'where the data comes from. Use it for questions like "what is FRPV?", "what is PV Check?", "what does ' +
    'DPE mean here?". ' + SOURCES_MEANING,
  inputSchema: SourceReferenceSchema,
  handler: (args: z.infer<typeof SourceReferenceSchema>) => {
    try {
      const list = args.source ? [resolveSource(args.source)] : SOURCE_CATALOG
      return textContent({ sources_meaning: SOURCES_MEANING, sources: list })
    } catch (err) {
      return errorContent(err)
    }
  },
})

mcp.tool('get_started', {
  description:
    'START HERE. Call this first when the user is new, asks what this server can do, or asks a vague question ' +
    'about DeepPVMapper / OpenPVMapper. Returns a plain-language introduction, example questions, which tool ' +
    'answers which kind of question, a glossary and the main caveats. Reply to the user in their own language.',
  inputSchema: z.strictObject({}),
  handler: () =>
    textContent({
      what_this_is:
        `OpenPVMapper (release ${RELEASE}) is an open database of photovoltaic installations on buildings and ` +
        'car-park canopies in mainland France: 1.33 million installations, 13.7 GWp, merged from eight sources ' +
        '(DeepPVMapper detections on IGN aerial imagery, OpenStreetMap, FRPV, energy performance certificates, ' +
        'PV Check community votes, expert checks, manual corrections, annotation campaigns). Each installation ' +
        'has a footprint, an estimated capacity, tilt and orientation, the first year it is seen, its building, ' +
        'its sources and a confidence score.',
      important_caveats: [
        'Not an exhaustive inventory: some installations are missing. No record does not mean no panels.',
        'Measured precision: 77% of records (87% of capacity); 95% for records seen by 2+ sources. Use min_confidence or the expected_* figures to account for false records.',
        'kwp, surface, tilt and azimuth are estimates, not measurements.',
        'first_seen is the first imagery year (or DPE date) on which the installation is visible, not a commissioning date.',
        'Not suitable on its own for site-specific commercial, regulatory or financial decisions.',
      ],
      example_questions: [
        'What is the installed rooftop PV capacity in Gironde (33)?',
        'Which 10 départements have the most capacity?',
        'How has PV grown in Hérault since 2010? (cumulative curve)',
        'Capacity per commune in the Rhône, only confident records (>= 0.9)?',
        'How many installations are confirmed by an energy certificate (DPE)?',
        'Is there PV on the building at 48.8566, 2.3522?',
        'Show me the large installations (> 250 kWp) first seen in 2023 in Nord.',
        'How reliable is this data for my use case?',
        'Give me a profile of département 31.',
      ],
      which_tool_for_what: {
        'Where do I start / what can you do?': 'get_started',
        'Which release / headline figures / licence': 'get_release_info',
        'How much can I trust this data?': 'get_data_quality_reference',
        'How much / how many, with filters, by commune / year / class / source': 'get_detection_stats',
        'Deployment curve over time (cumulative)': 'get_capacity_curve',
        'Capacity ranking of départements': 'get_department_capacity_stats',
        'One-call overview of a département': 'get_department_profile',
        'Exact counts with filters get_detection_stats lacks (tilt, RNB, canopy…)': 'count_detections / aggregate_detection_capacity',
        'Which sources contain the data': 'get_source_breakdown / get_source_reference',
        'Completeness of each field': 'get_field_coverage',
        'Distribution by size / tilt / orientation / confidence / year': 'get_field_distribution',
        'What does this field mean?': 'get_field_reference',
        'List installations': 'search_detections',
        'Installations around a point / on a building': 'get_detections_near / get_detections_by_rnb',
        'Installations in a map area, with footprints': 'get_detections_in_bbox',
        'Everything about one installation': 'get_detection_details',
        'Pending, unverified community edits': 'get_community_activity / get_community_activity_in_area',
      },
      glossary: {
        kWp: 'Kilowatt-peak: nominal DC capacity of a PV installation.',
        'département / dpt': 'French administrative area, identified by a code such as "33" (Gironde) or "2A".',
        INSEE: 'Official code identifying a French commune.',
        confidence: 'Probability that a record is real PV (1 = validated).',
        'default view': 'All records except removed ones (validated = false).',
        'imagery vintage': 'A campaign of IGN aerial images of a département (every ~3 years).',
        DPE: 'Diagnostic de performance énergétique: energy performance certificate, some of which declare PV.',
        RNB: 'Référentiel National des Bâtiments: national building register, with a stable id per building.',
        sources: SOURCES_MEANING,
      },
      license_and_attribution:
        'ODbL 1.0 (since release 2027.01): attribution "OpenPVMapper — DeepPVMapper (https://deeppvmapper.fr), ' +
        '© OpenStreetMap contributors", and share-alike for derived databases. Please do not use the data to ' +
        'identify or target individuals or households. For national-scale processing, download the release ' +
        '(national, regional or departmental files) rather than querying this API.',
      links: {
        website: 'https://deeppvmapper.fr',
        documentation: 'https://deeppvmapper.fr/content/data-documentation.html',
        changelog: 'https://deeppvmapper.fr/content/changelog.html',
        huggingface: 'https://huggingface.co/datasets/gabrielkasmi/openpvmapper',
        zenodo: 'https://doi.org/10.5281/zenodo.21534856',
        discussions: 'https://github.com/gabrielkasmi/deeppvmapper/discussions/19',
      },
    }),
})

// --- HTTP wiring (Supabase Edge Functions pattern) -------------------------
//
// Supabase routes a request to this function at /functions/v1/<function-name>/*.
// The function is named "mcp" (see supabase/config.toml), so the final MCP
// endpoint is /functions/v1/mcp/mcp (full URL: https://<project-ref>.supabase.co/functions/v1/mcp/mcp).

const transport = new StreamableHttpTransport()
export const httpHandler = transport.bind(mcp)

const app = new Hono()
const mcpApp = new Hono()

mcpApp.get('/', (c) =>
  c.json({
    message: 'DeepPVMapper MCP server',
    endpoints: { mcp: '/mcp' },
    docs: 'https://deeppvmapper.fr',
  }),
)

mcpApp.all('/mcp', async (c) => {
  return await httpHandler(c.req.raw)
})

// Mount prefix must match the function name for Supabase's routing.
app.route('/mcp', mcpApp)

// Only start the HTTP server under Deno. When this module is imported by stdio.ts (Node), the
// server is driven over stdin/stdout instead.
if (runtime.Deno?.serve) runtime.Deno.serve(app.fetch)
