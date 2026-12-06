// PyTorch stores one row per gate unit in input, forget, candidate, output order.
function lstmStep(input, hidden, cell, layer) {
  const size = hidden.length;
  const gates = new Float32Array(4 * size);
  for (let row = 0; row < gates.length; row++) {
    let total = layer.bi[row] + layer.bh[row];
    const xi = row * input.length;
    const hi = row * size;
    for (let i = 0; i < input.length; i++) total += input[i] * layer.wi[xi + i];
    for (let i = 0; i < size; i++) total += hidden[i] * layer.wh[hi + i];
    gates[row] = total;
  }
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  for (let i = 0; i < size; i++) {
    cell[i] = sigmoid(gates[i + size]) * cell[i] +
      sigmoid(gates[i]) * Math.tanh(gates[i + 2 * size]);
    hidden[i] = sigmoid(gates[i + 3 * size]) * Math.tanh(cell[i]);
  }
}

export function tokenize(text) {
  return text.normalize("NFKC").toLowerCase().match(/[\p{L}\p{N}_]+(?:['’][\p{L}\p{N}_]+)*|[^\p{L}\p{N}_\s]/gu) || [];
}

export function loadModel(meta, bytes) {
  const arrays = Object.fromEntries(Object.entries(meta.layout).map(([key, v]) =>
    [key, new Float32Array(bytes, v.offset, v.elements)]));
  const layer = name => ({
    wi: arrays[name + ".weight_ih_l0"], wh: arrays[name + ".weight_hh_l0"],
    bi: arrays[name + ".bias_ih_l0"], bh: arrays[name + ".bias_hh_l0"]
  });
  const encoder = layer("encoder"), decoder = layer("decoder");
  const vocab = meta.vocabulary, lookup = new Map(vocab.map((word, i) => [word, i]));
  const {embedding, hidden, max_source, max_steps} = meta.config;
  const embed = id => arrays["embedding.weight"].subarray(id * embedding, (id + 1) * embedding);
  return text => {
    const tokens = tokenize(text);
    if (!tokens.length) throw new Error("Enter an article before summarizing.");
    const state = new Float32Array(hidden), cell = new Float32Array(hidden);
    for (const token of tokens.slice(0, max_source)) {
      lstmStep(embed(lookup.get(token) ?? 1), state, cell, encoder);
    }
    const generated = [];
    let id = 2;
    for (let step = 0; step < max_steps; step++) {
      lstmStep(embed(id), state, cell, decoder);
      let best = -Infinity;
      for (let row = 1; row < vocab.length; row++) {
        if (row === 2) continue;
        let score = arrays["projection.bias"][row];
        const offset = row * hidden;
        for (let i = 0; i < hidden; i++) score += state[i] * arrays["projection.weight"][offset + i];
        if (score > best) { best = score; id = row; }
      }
      if (id === 3) break;
      generated.push(vocab[id]);
    }
    return {summary: generated.join(" ").replace(/\s+([,.;:!?%)\]])/g, "$1").replace(/([(\[])\s+/g, "$1"),
      used: Math.min(tokens.length, max_source), total: tokens.length, ended: id === 3};
  };
}
