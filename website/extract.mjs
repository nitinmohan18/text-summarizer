const stop = new Set("a an the and or for but so in on at to from by of as is are was were will has have had be been it its he she they their his her that this these those who with which would could can said".split(" "));
const segmenter = typeof Intl.Segmenter === "function"
  ? new Intl.Segmenter("en", {granularity: "sentence"}) : null;

export function words(text) {
  return text.match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu) || [];
}

export function extract(text) {
  const segments = segmenter ? segmenter.segment(text) : text.match(/[^.!?]+[.!?]*|[.!?]+/g) || [];
  const seen = new Set(), frequency = new Map(), candidates = [];
  for (const part of segments) {
    const sentence = (segmenter ? part.segment : part).trim();
    const tokens = words(sentence.toLowerCase());
    const key = tokens.join(" ");
    if (!key || seen.has(key)) continue;
    seen.add(key);
    const terms = new Set(tokens.filter(word => !stop.has(word)));
    for (const word of terms) frequency.set(word, (frequency.get(word) || 0) + 1);
    candidates.push({sentence, terms, index: candidates.length});
  }
  for (const row of candidates) {
    let shared = 0;
    for (const term of row.terms) shared += Math.log(frequency.get(term));
    // News leads tend to identify the event. Repeated content words provide topic evidence.
    row.score = shared / Math.max(1, row.terms.size) + 1 / (1 + row.index);
  }
  const selected = [], covered = new Set();
  const limit = Math.min(3, Math.ceil(candidates.length / 3));
  for (let pick = 0; pick < limit; pick++) {
    let best = null, bestScore = -Infinity;
    for (const row of candidates) {
      if (selected.includes(row)) continue;
      let overlap = 0;
      for (const term of row.terms) if (covered.has(term)) overlap++;
      const share = overlap / Math.max(1, row.terms.size);
      if (share > 0.85) continue;
      const score = row.score - share;
      if (score > bestScore) { best = row; bestScore = score; }
    }
    if (!best) break;
    selected.push(best);
    for (const term of best.terms) covered.add(term);
  }
  return selected.sort((a,b) => a.index - b.index).map(row => row.sentence).join(" ");
}
