// PyTorch orders its LSTM gates as input, forget, candidate, output.
export function tokenize(text) {
  return text.normalize("NFKC").toLowerCase().match(/[\p{L}\p{N}_]+(?:['’][\p{L}\p{N}_]+)*|[^\p{L}\p{N}_\s]/gu) || [];
}

function scalarMatvec(weights, input, output) {
  let offset = 0;
  for (let row = 0; row < output.length; row++) {
    let total = 0;
    for (let col = 0; col < input.length; col++) total += weights[offset++] * input[col];
    output[row] = total;
  }
}

export function loadModel(meta, bytes, module) {
  const {embedding, hidden, max_source, max_steps} = meta.config;
  const vocab = meta.vocabulary;
  const totalWeights = Object.values(meta.layout).reduce((sum, v) => sum + v.elements, 0);
  if (meta.format !== "float32-byteplanes" || bytes.byteLength !== totalWeights * 4)
    throw new Error("The model download is incomplete or outdated. Reload and try again.");
  const required = 4 * (totalWeights + hidden * 10 + vocab.length);
  const useSimd = module && hidden % 4 === 0 && embedding % 4 === 0;
  const memory = useSimd ? new WebAssembly.Memory({initial: Math.ceil(required / 65536)}) : null;
  const buffer = memory ? memory.buffer : new ArrayBuffer(required);
  const source = new Uint8Array(bytes), bits = new Uint32Array(buffer, 0, totalWeights);
  // Grouping like-significance bytes before gzip preserves every trained weight.
  for (const {offset, elements} of Object.values(meta.layout)) {
    const dest = offset / 4;
    for (let i = 0; i < elements; i++) {
      const pos = offset + i;
      bits[dest + i] = source[pos] | source[pos + elements] << 8 |
        source[pos + elements * 2] << 16 | source[pos + elements * 3] << 24;
    }
  }

  const kernel = memory && new WebAssembly.Instance(module, {env: {memory}}).exports.matvec;
  const multiply = kernel ? (w, x, y) => kernel(w.byteOffset, x.byteOffset, y.byteOffset, y.length, x.length) : scalarMatvec;
  const tensor = name => {
    const {offset, elements} = meta.layout[name];
    return new Float32Array(buffer, offset, elements);
  };
  let offset = 4 * totalWeights;
  const scratch = length => {
    const array = new Float32Array(buffer, offset, length);
    offset += array.byteLength;
    return array;
  };
  const state = scratch(hidden), cell = scratch(hidden);
  const gates = scratch(4 * hidden), recurrent = scratch(4 * hidden), scores = scratch(vocab.length);
  const embeddings = tensor("embedding.weight");
  const projection = tensor("projection.weight"), bias = tensor("projection.bias");
  const lookup = new Map(vocab.map((word, id) => [word, id]));
  function makeStep(name) {
    const wi = tensor(name + ".weight_ih_l0"), wh = tensor(name + ".weight_hh_l0");
    const bi = tensor(name + ".bias_ih_l0"), bh = tensor(name + ".bias_hh_l0");
    const sigmoid = x => 1 / (1 + Math.exp(-x));
    return id => {
      multiply(wi, embeddings.subarray(id * embedding, (id + 1) * embedding), gates);
      multiply(wh, state, recurrent);
      for (let i = 0; i < gates.length; i++) gates[i] += recurrent[i] + bi[i] + bh[i];
      for (let i = 0; i < hidden; i++) {
        cell[i] = sigmoid(gates[i + hidden]) * cell[i] + sigmoid(gates[i]) * Math.tanh(gates[i + 2 * hidden]);
        state[i] = sigmoid(gates[i + 3 * hidden]) * Math.tanh(cell[i]);
      }
    };
  }
  const encode = makeStep("encoder"), decode = makeStep("decoder");
  return text => {
    const tokens = tokenize(text);
    if (!tokens.length) throw new Error("Enter an article before summarizing.");
    state.fill(0); cell.fill(0);
    const used = Math.min(tokens.length, max_source);
    for (let i = 0; i < used; i++) encode(lookup.get(tokens[i]) ?? 1);
    const generated = [];
    let id = 2;
    for (let step = 0; step < max_steps; step++) {
      decode(id);
      multiply(projection, state, scores);
      let best = -Infinity;
      for (let row = 1; row < vocab.length; row++) {
        const score = scores[row] + bias[row];
        if (row !== 2 && score > best) { best = score; id = row; }
      }
      if (id === 3) break;
      generated.push(vocab[id]);
    }
    return {summary: generated.join(" ").replace(/\s+([,.;:!?%)\]])/g, "$1").replace(/([(\[])\s+/g, "$1"),
      used, total: tokens.length, ended: id === 3};
  };
}
