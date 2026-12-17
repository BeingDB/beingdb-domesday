// Extract BeingDB claim facts from the Lincolnshire miiify annotations using a local LM Studio model.
// Usage: node extract.mjs [--model qwen3-coder-30b-a3b-instruct-mlx] [--out runs/qwen] [--limit N] [--only <local id>] [--query-layer-only]
import fs from "node:fs";
import path from "node:path";

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1]]] : acc), [])
);
const MANIFEST = args.manifest ?? "http://localhost:8080/iiif/lincolnshire.json";
const MIIIFY = args.miiify ?? "http://localhost:8080/miiify/";
const LMSTUDIO = args.lmstudio ?? "http://localhost:1234/v1";
const MODEL = args.model ?? "qwen3-coder-30b-a3b-instruct-mlx";
const LIMIT = args.limit ? Number(args.limit) : Infinity;
const DIR = path.dirname(new URL(import.meta.url).pathname);
const ROOT = path.resolve(DIR, args.out ?? ".");
const OUT = path.join(ROOT, "predicates");
const DONE = path.join(ROOT, "done.txt");
const REJECTED = path.join(ROOT, "rejected.log");

const PROMPT = fs.readFileSync(path.join(DIR, "prompt.txt"), "utf8");
const SYSTEM = MODEL.includes("gpt-oss") ? `Reasoning: medium\n${PROMPT}` : PROMPT;

const MODEL_ARITY = {
  entity_type: 2, preferred_label: 2, alternate_label: 2, resolution: 2,
  measurement: 5, relationship: 4, presence: 3, textual_interpretation: 2,
  claim_period: 2, confidence: 2, review_status: 2, issue: 4,
};
const CLAIM_PREDICATES = new Set(["measurement", "relationship", "presence", "textual_interpretation"]);
const CLAIM_ATTACHED = new Set(["claim_period", "confidence", "review_status"]);

// Registries come from prompt.txt so the prompt stays the single source of truth.
const vocab = (label) => new Set(PROMPT.match(new RegExp(`^${label}:\\s+(.*)$`, "m"))[1].split(",").map((s) => s.trim()));
const MEASURES = vocab("Measure");
const UNITS = vocab("Unit");
const RELATIONS = vocab("Relation");
const RESOURCES = vocab("Resource");
const TITLES = vocab("Title");
const PERIODS = new Set(["before_1066", "now"]);
const TYPES = new Set(["place", "person", "institution", "estate"]);
const STATUSES = new Set(["llm_extracted", "needs_review"]);
const ATOM = /^[a-z][a-z0-9_]*$/;
const AGENT = ["person", "institution"];
const KIN = [["person"], ["person"]];
const RELATION_TYPES = {
  held_by: [["estate", "place", "institution"], AGENT],
  holds_from: [AGENT, AGENT],
  successor_of: [AGENT, AGENT],
  claimed_by: [["estate"], AGENT],
  located_in: [["estate", "place", "institution"], ["place"]],
  son_of: KIN, daughter_of: KIN, father_of: KIN, brother_of: KIN, nephew_of: KIN, wife_of: KIN, kinsman_of: KIN,
};

function check({ name, args: [a, b, c, d, e] }, types) {
  const entity = (x) => ATOM.test(x) && types.has(x);
  switch (name) {
    case "entity_type": return ATOM.test(a) && TYPES.has(b) ? null : `bad entity_type ${a} ${b}`;
    case "preferred_label":
    case "alternate_label": return ATOM.test(a) && /^".*"@en$/.test(b) ? null : "bad label";
    case "resolution": return b === "unresolved" ? null : `bad resolution ${b}`;
    case "measurement":
      if (!entity(b)) return `undeclared entity ${b}`;
      if (!MEASURES.has(c)) return `unknown measure ${c}`;
      if (!/^-?\d+(\.\d+)?$/.test(d)) return `bad value ${d}`;
      return UNITS.has(e) ? null : `unknown unit ${e}`;
    case "relationship":
      if (!entity(b)) return `undeclared entity ${b}`;
      if (!RELATIONS.has(c)) return `unknown relation ${c}`;
      if (c === "has_title") return TITLES.has(d) ? null : `unknown title ${d}`;
      if (!entity(d)) return `undeclared entity ${d}`;
      if (b === d) return "relation to itself";
      const [from, to] = RELATION_TYPES[c];
      return from.includes(types.get(b)) && to.includes(types.get(d)) ? null : `${c} cannot link ${types.get(b)} to ${types.get(d)}`;
    case "presence":
      if (!entity(b)) return `undeclared entity ${b}`;
      return RESOURCES.has(c) ? null : `unknown resource ${c}`;
    case "claim_period": return PERIODS.has(b) ? null : `unknown period ${b}`;
    case "confidence": return /^(0(\.\d+)?|1(\.0+)?)$/.test(b) ? null : `bad confidence ${b}`;
    case "review_status": return STATUSES.has(b) ? null : `bad status ${b}`;
    default: return null;
  }
}

const q = (s) => `"${s.replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\r?\n/g, "\\n")}"`;

// Split "a, \"b, c\"@en, 3" into top-level arguments, respecting quoted strings.
function splitArgs(s) {
  const out = [];
  let cur = "", inStr = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (inStr && c === "\\") { cur += c + (s[++i] ?? ""); continue; }
    if (c === '"') inStr = !inStr;
    if (c === "," && !inStr) { out.push(cur.trim()); cur = ""; continue; }
    cur += c;
  }
  if (cur.trim()) out.push(cur.trim());
  return inStr ? null : out;
}

function parseFact(line) {
  const m = /^([a-z][a-z0-9_]*)\((.*)\)\.$/.exec(line);
  if (!m) return null;
  const parts = splitArgs(m[2]);
  return parts ? { name: m[1], args: parts } : null;
}

// Existing facts per file, so re-runs never write duplicates.
fs.mkdirSync(OUT, { recursive: true });
const seen = new Map();
function emit(name, line) {
  if (!seen.has(name)) {
    const file = path.join(OUT, `${name}.pl`);
    seen.set(name, new Set(fs.existsSync(file) ? fs.readFileSync(file, "utf8").split("\n").filter(Boolean) : []));
  }
  const set = seen.get(name);
  if (set.has(line)) return;
  set.add(line);
  fs.appendFileSync(path.join(OUT, `${name}.pl`), line + "\n");
}

// Known entities (id -> {type, label}) from earlier runs, offered to the model for reuse.
const entities = new Map();
function remember(fact) {
  const [id, value] = fact.args;
  if (id.includes("_unresolved_")) return;
  const e = entities.get(id) ?? {};
  if (fact.name === "entity_type") e.type = value;
  if (fact.name === "preferred_label") e.label = value;
  entities.set(id, e);
}
for (const name of ["entity_type", "preferred_label"]) {
  const file = path.join(OUT, `${name}.pl`);
  if (!fs.existsSync(file)) continue;
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    const f = parseFact(line);
    if (f) remember(f);
  }
}

const registry = new Set();
for (const line of fs.readFileSync(path.join(DIR, "registry.pl"), "utf8").split("\n")) {
  const f = parseFact(line.trim());
  if (!f) continue;
  remember(f);
  registry.add(f.args[0]);
  emit(f.name, line.trim());
}

// Entity ids declared by the last few annotations of each miiify container, so nearby context is reused.
const recent = [];

function knownEntitiesFor(local, text) {
  const container = local.split("/")[0];
  const lower = text.toLowerCase();
  const ids = new Set([...registry, ...recent.filter((r) => r.container === container).slice(-3).flatMap((r) => r.ids)]);
  for (const [id, { label }] of entities) {
    const plain = (label ?? "").replace(/^"|"(@\w+)?$/g, "").replace(/\s*\(.*\)$/, "").toLowerCase();
    if (plain && lower.includes(plain)) ids.add(id);
  }
  const lines = [];
  for (const id of ids) {
    const e = entities.get(id);
    if (!e?.type || !e?.label) continue;
    lines.push(`entity_type(${id}, ${e.type}).`, `preferred_label(${id}, ${e.label}).`);
    if (lines.length >= 60) break;
  }
  return lines.length ? "\n" + lines.join("\n") : "none";
}

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${url}`);
  return res.json();
}

async function* annotations(manifest) {
  for (const canvas of manifest.items) {
    for (const page of canvas.annotations ?? []) {
      let next = page.id;
      while (next) {
        const data = await getJson(next);
        yield* data.items ?? [];
        next = typeof data.next === "string" ? data.next : data.next?.id;
      }
    }
  }
}

async function complete(user, followUp = []) {
  const res = await fetch(`${LMSTUDIO}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: MODEL,
      temperature: 0.2,
      max_tokens: 8192,
      messages: [{ role: "system", content: SYSTEM }, { role: "user", content: user }, ...followUp],
    }),
  });
  if (!res.ok) throw new Error(`LM Studio ${res.status}: ${await res.text()}`);
  const choice = (await res.json()).choices[0];
  if (choice.finish_reason === "length") throw new Error("output truncated at max_tokens");
  return choice.message.content ?? "";
}

function provenance(local, targets, claims) {
  const body = `${local}#body-en`;
  emit("annotation_body", `annotation_body(${q(local)}, ${q(body)}).`);
  emit("body_language", `body_language(${q(body)}, en).`);
  emit("generated_id", `generated_id(${q(body)}).`);
  for (const t of targets) {
    emit("annotation_target", `annotation_target(${q(local)}, ${q(t)}).`);
    const m = /^(.*)#xywh=(\d+),(\d+),(\d+),(\d+)$/.exec(t);
    if (m) {
      emit("target_canvas", `target_canvas(${q(t)}, ${q(m[1])}).`);
      emit("target_xywh", `target_xywh(${q(t)}, ${m[2]}, ${m[3]}, ${m[4]}, ${m[5]}).`);
    }
  }
  for (const c of claims) {
    emit("evidenced_by", `evidenced_by(${c}, ${q(local)}).`);
    emit("claim_source_body", `claim_source_body(${c}, ${q(body)}).`);
    for (const t of targets) emit("claim_source_target", `claim_source_target(${c}, ${q(t)}).`);
    emit("extraction_method", `extraction_method(${c}, llm_extracted).`);
  }
}

// Query layer: direct, declared predicates derived from the claims, for the chatbot to query.
const MONEY_PENCE = { pound: 240, shilling: 12, penny: 1, mark_silver: 160 };
const KIN_RELATIONS = ["son_of", "daughter_of", "father_of", "brother_of", "nephew_of", "wife_of", "kinsman_of"];
const QUERY_RELATIONS = {
  held_by: ["Holding, Holder, Period, Claim", "The holding (estate, place or institution) was held by the holder in the period: before_1066, now or unstated."],
  holds_from: ["Tenant, Lord, Period, Claim", "The tenant holds land from the lord in the period: before_1066, now or unstated."],
  located_in: ["Thing, Place, Claim", "The estate or place lies in the place."],
  successor_of: ["Successor, Predecessor, Claim", "The successor holds in place of the predecessor."],
  claimed_by: ["Holding, Claimant, Claim", "The holding is claimed by the claimant."],
  ...Object.fromEntries(KIN_RELATIONS.map((r) => [r, ["Person, Relative, Claim", `The person is the ${r.replace(/_/g, " ")} the relative.`]])),
};
const CLASS_DESCRIPTIONS = {
  person: "A person named in the record.",
  place: "A place named in the record.",
  estate: "A holding described by one Domesday entry.",
  institution: "A church, abbey, bishopric or other body.",
};

function buildQueryLayer() {
  const read = (name) => {
    const file = path.join(OUT, `${name}.pl`);
    return fs.existsSync(file) ? fs.readFileSync(file, "utf8").split("\n").map(parseFact).filter(Boolean) : [];
  };
  const period = new Map(read("claim_period").map((f) => [f.args[0], f.args[1]]));
  const when = (claim) => period.get(claim) ?? "unstated";
  const layer = new Map();
  const add = (name, roles, description, args) => {
    if (!layer.has(name)) layer.set(name, { roles, description, lines: new Set() });
    layer.get(name).lines.add(`${name}(${args.join(", ")}).`);
  };

  for (const { args: [c, s, r, o] } of read("relationship")) {
    if (r === "has_title") add("has_title", "Person, Title, Claim", "The person has the title, e.g. king, earl, bishop, priest, lawman.", [s, o, c]);
    else if (r === "held_by" || r === "holds_from") add(r, ...QUERY_RELATIONS[r], [s, o, when(c), c]);
    else if (QUERY_RELATIONS[r]) add(r, ...QUERY_RELATIONS[r], [s, o, c]);
  }
  for (const { args: [c, s, resource] } of read("presence")) {
    add("has_resource", "Subject, Resource, Claim", "The estate, place or person has the resource or right, e.g. church, mill, hall, full_jurisdiction.", [s, resource, c]);
  }
  for (const { args: [c, s, m, v, u] } of read("measurement")) {
    add(m, "Subject, Value, Unit, Period, Claim", `Recorded ${m.replace(/_/g, " ")} of an estate or place, with its unit and period: before_1066, now or unstated.`, [s, v, u, when(c), c]);
    if (MONEY_PENCE[u]) add("pence_value", "Claim, Pence", "A money measurement converted to pence (1 pound = 240, 1 shilling = 12, 1 mark of silver = 160) so values can be compared.", [c, Math.round(Number(v) * MONEY_PENCE[u])]);
  }
  for (const { args: [e, l] } of read("preferred_label")) add("label", "Thing, Name", "The display name of an entity.", [e, l]);
  for (const { args: [e, l] } of read("alternate_label")) add("alias", "Thing, Name", "Another form of an entity's name as written in the text.", [e, l]);
  for (const { args: [e, type] } of read("entity_type")) if (CLASS_DESCRIPTIONS[type]) add(type, "Entity", CLASS_DESCRIPTIONS[type], [e]);

  // Remove files from the previous build so measures that disappeared do not linger.
  const listFile = path.join(ROOT, "query-layer.txt");
  if (fs.existsSync(listFile)) for (const name of fs.readFileSync(listFile, "utf8").split("\n").filter(Boolean)) fs.rmSync(path.join(OUT, `${name}.pl`), { force: true });
  for (const [name, { roles, description, lines }] of layer) {
    fs.writeFileSync(path.join(OUT, `${name}.pl`), `%! ${name}(${roles})\n% ${description}\n${[...lines].sort().join("\n")}\n`);
  }
  fs.writeFileSync(listFile, [...layer.keys()].sort().join("\n") + "\n");
  console.log(`query layer: ${layer.size} predicates, ${[...layer.values()].reduce((n, p) => n + p.lines.size, 0)} facts`);
}

if ("query-layer-only" in args) {
  buildQueryLayer();
  process.exit(0);
}

const done = new Set(fs.existsSync(DONE) ? fs.readFileSync(DONE, "utf8").split("\n").filter(Boolean) : []);
const manifest = await getJson(MANIFEST);

for (const canvas of manifest.items) {
  const service = canvas.items?.[0]?.items?.[0]?.body?.service?.[0]?.id;
  if (service) emit("canvas_image", `canvas_image(${q(canvas.id)}, ${q(service.split("/iiif/")[1])}).`);
}

let processed = 0;
for await (const anno of annotations(manifest)) {
  if (processed >= LIMIT) break;
  if (!anno.id.startsWith(MIIIFY)) continue;
  const local = anno.id.slice(MIIIFY.length);
  if (args.only && local !== args.only) continue;
  if (done.has(local)) continue;
  const text = (Array.isArray(anno.body) ? anno.body : [anno.body]).find((b) => b?.language === "en")?.value;
  if (!text) { fs.appendFileSync(REJECTED, `${local}\tno English body\n`); continue; }

  const ref = local.split("/")[1].replace(/^\d+-/, "");
  const user = `ANNOTATION: ${local}\nREF: ${ref}\nTEXT: ${text}\nKNOWN ENTITIES: ${knownEntitiesFor(local, text)}`;
  process.stdout.write(`${local} ... `);

  let output;
  try {
    output = await complete(user);
  } catch (err) {
    if (err.message.startsWith("LM Studio")) {
      console.log(`failed: ${err.message}`);
      process.exit(1);
    }
    console.log(`skipped (${err.message}); will retry on next run`);
    continue;
  }

  let rejected = 0;
  const reject = (raw, reason) => {
    fs.appendFileSync(REJECTED, `${local}\t${reason}\t${raw}\n`);
    rejected++;
  };

  const parsed = [];
  const parseOutput = (text) => {
    for (const raw of text.replace(/```[a-z]*/g, "").split("\n").map((l) => l.trim())) {
      if (!raw || raw === "Expected output:") continue;
      let line = raw.replaceAll('"SRC#', `"${local}#`);
      // Repair a stray closing quote after an atom, e.g. llm_extracted").
      if ((line.match(/(?<!\\)"/g) ?? []).length % 2 === 1) line = line.replace(/([a-z0-9_])"\)\.$/, "$1).");
      const fact = parseFact(line);
      if (!fact || MODEL_ARITY[fact.name] !== fact.args.length || line.includes("SRC")) reject(raw, "syntax or unknown predicate");
      else parsed.push({ raw, line, fact });
    }
  };
  parseOutput(output);

  const types = new Map([...entities].map(([id, e]) => [id, e.type]));
  const declare = () => {
    for (const { fact } of parsed) if (fact.name === "entity_type" && ATOM.test(fact.args[0])) types.set(fact.args[0], fact.args[1]);
  };
  declare();

  // Ask once for declarations of entities the model used but did not declare.
  const missing = new Set();
  for (const { fact: { name, args: a } } of parsed) {
    const refs = name === "measurement" || name === "presence" ? [a[1]] : name === "relationship" ? (a[2] === "has_title" ? [a[1]] : [a[1], a[3]]) : [];
    for (const r of refs) if (ATOM.test(r) && !types.has(r)) missing.add(r);
  }
  if (missing.size) {
    try {
      parseOutput(await complete(user, [
        { role: "assistant", content: output },
        { role: "user", content: `You used these entities without declaring them: ${[...missing].join(", ")}. Output ONLY their entity_type and preferred_label facts (plus resolution and issue if unresolved), nothing else.` },
      ]));
      declare();
    } catch (err) {
      console.log(`declaration follow-up failed: ${err.message}`);
    }
  }

  const valid = [];
  for (const p of parsed) {
    const isClaimFact = CLAIM_PREDICATES.has(p.fact.name) || CLAIM_ATTACHED.has(p.fact.name);
    const err = isClaimFact && !p.fact.args[0].startsWith(`"${local}#`) ? "bad claim id" : check(p.fact, types);
    if (err) reject(p.raw, err);
    else valid.push(p);
  }

  // Same label under a different id is a possible duplicate entity; flag it for review rather than merge.
  const byLabel = new Map([...entities].filter(([, e]) => e.label).map(([id, e]) => [e.label, id]));
  for (const { fact } of valid) {
    if (fact.name !== "preferred_label") continue;
    const [id, label] = fact.args;
    const other = byLabel.get(label);
    if (other && other !== id) emit("issue", `issue(${id}, possible_duplicate, medium, ${q(`Same label as ${other}.`)}@en).`);
    else byLabel.set(label, id);
  }

  const claims = new Set(valid.filter((p) => CLAIM_PREDICATES.has(p.fact.name)).map((p) => p.fact.args[0]));
  const used = new Set();
  let kept = 0;
  for (const { raw, line, fact } of valid) {
    const subject = fact.args[0];
    const orphan = CLAIM_ATTACHED.has(fact.name) || (fact.name === "issue" && subject.startsWith('"'));
    if (orphan && !claims.has(subject)) { reject(raw, "claim rejected or missing"); continue; }
    if (fact.name === "entity_type" || fact.name === "preferred_label") remember(fact);
    for (const a of fact.args) if (types.has(a) && !a.includes("_unresolved_")) used.add(a);
    emit(fact.name, line);
    kept++;
  }
  recent.push({ container: local.split("/")[0], ids: [...used] });

  provenance(local, [anno.target].flat().map((t) => (typeof t === "string" ? t : t.id)), claims);
  if (claims.size === 0) {
    console.log(`no claims (${kept} facts, ${rejected} rejected); not marked done, will retry on next run`);
    continue;
  }
  fs.appendFileSync(DONE, local + "\n");
  done.add(local);
  processed++;
  console.log(`${claims.size} claims, ${kept} facts, ${rejected} rejected`);
}

buildQueryLayer();
