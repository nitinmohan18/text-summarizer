import {words} from "./extract.mjs";

const splitter = globalThis.Intl?.Segmenter && new Intl.Segmenter("en", {granularity:"sentence"});
const stop = new Set("a an are as at be been but by for from had has have he her his i in is it its of on or she that the their they this to was were which will with would".split(" "));
const boilerplate = /^(by\s*\.|published\s*:|updated\s*:|click here|share this|read more\b|follow us\b)/i;

export function analyze(text) {
  const parts = splitter ? splitter.segment(text) : text.matchAll(/[^.!?]+[.!?]*|[.!?]+/g);
  const rows = [], frequency = new Map(), seen = new Set();
  for (const part of parts) {
    const raw = part.segment ?? part[0];
    const sentence = raw.trim();
    const tokens = words(sentence);
    const lower = tokens.map(w => w.toLowerCase()), key = lower.join(" ");
    if (!key || seen.has(key)) continue;
    seen.add(key);
    const terms = new Set(lower.filter(w => !stop.has(w)));
    for (const word of terms) frequency.set(word, (frequency.get(word) || 0) + 1);
    const start = part.index + raw.indexOf(sentence);
    rows.push({sentence, start, end:start + sentence.length, terms, tokens, lower, index:rows.length});
  }
  const lead = rows[0]?.terms;
  for (const row of rows) {
    const n = row.tokens.length, k = Math.max(1,row.terms.size);
    let shared = 0, leadWords = 0;
    for (const term of row.terms) {
      shared += Math.log(frequency.get(term));
      if (lead.has(term)) leadWords++;
    }
    row.features = [
      row.index, row.index / rows.length, n, row.terms.size / n,
      shared / k, leadWords / k, row.tokens.filter(w => /^\p{Lu}/u.test(w)).length / n,
      row.tokens.filter(w => /\d/.test(w)).length / n,
      Number(/["“”]/.test(row.sentence)), Number(/^(he|she|they|it|this|that|but|however)\b/i.test(row.sentence)),
      Number(boilerplate.test(row.sentence)), Math.log1p(rows.length)
    ];
  }
  return rows;
}

function score(features, model) {
  let value = model.bias;
  for (const tree of model.trees) {
    let node = tree[0];
    while (node.length > 1) node = tree[features[node[0]] <= node[1] ? node[2] : node[3]];
    value += node[0];
  }
  return value;
}

export function makeBrief(text, model, length = "standard") {
  const rows = analyze(text);
  const candidates = rows.filter(r => !boilerplate.test(r.sentence) && r.tokens.length >= 4);
  const pool = candidates.length ? candidates : rows;
  for (const row of pool) row.relevance = score(row.features, model);
  const limit = Math.min(({short:1,standard:3,detailed:5})[length] ?? 3, Math.ceil(pool.length / 2));
  const selected = [], covered = new Set();
  for (let i = 0; i < limit; i++) {
    let best, bestValue = -Infinity;
    for (const row of pool) {
      if (selected.includes(row)) continue;
      let overlap = 0;
      for (const t of row.terms) if (covered.has(t)) overlap++;
      const fraction = overlap / Math.max(1,row.terms.size);
      if (fraction > 0.85) continue;
      const value = row.relevance - 0.08 * fraction;
      if (value > bestValue) { best = row; bestValue = value; }
    }
    if (!best) break;
    selected.push(best);
    for (const term of best.terms) covered.add(term);
  }
  return selected.sort((a,b) => a.index-b.index).map(({sentence,start,end,index}) => ({sentence,start,end,index}));
}
