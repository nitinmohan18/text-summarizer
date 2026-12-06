from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from .data import BOS, EOS, PAD, UNK, TOKENIZER, Config, detokenize, tokenize


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config.embedding, padding_idx=PAD)
        self.encoder = nn.LSTM(config.embedding, config.hidden, batch_first=True)
        self.decoder = nn.LSTM(config.embedding, config.hidden, batch_first=True)
        self.projection = nn.Linear(config.hidden, vocab_size)

    def encode(self, source, lengths):
        packed = pack_padded_sequence(self.embedding(source), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, states = self.encoder(packed)
        return states

    def forward(self, source, lengths, decoder_input):
        states = self.encode(source, lengths)
        hidden, _ = self.decoder(self.embedding(decoder_input), states)
        return self.projection(hidden)

    def generate(self, source, lengths, max_steps):
        states = self.encode(source, lengths)
        previous = source.new_full((len(source), 1), BOS)
        finished = torch.zeros(len(source), dtype=torch.bool, device=source.device)
        steps = []
        for _ in range(max_steps):
            hidden, states = self.decoder(self.embedding(previous), states)
            scores = self.projection(hidden[:, 0])
            scores[:, [PAD, BOS]] = -torch.inf
            token = scores.argmax(dim=-1).masked_fill(finished, EOS)
            steps.append(token)
            finished |= token.eq(EOS)
            if finished.all():
                break
            previous = token.unsqueeze(1)
        return torch.stack(steps, dim=1).cpu().tolist()


class Summarizer:
    def __init__(self, checkpoint, device="cpu"):
        saved = torch.load(Path(checkpoint), map_location=device, weights_only=True)
        if saved["tokenizer"] != TOKENIZER:
            raise ValueError("The checkpoint requires a different tokenizer.")
        self.config = Config(**saved["config"])
        self.words = saved["vocabulary"]
        self.lookup = {word: i for i, word in enumerate(self.words)}
        self.model = Seq2Seq(len(self.words), self.config).to(device)
        self.model.load_state_dict(saved["weights"])
        self.model.eval()
        self.device = device

    @torch.inference_mode()
    def summarize_batch(self, texts):
        if not texts:
            return []
        tokens = [tokenize(text) for text in texts]
        if any(not row for row in tokens):
            raise ValueError("Enter an article with at least one non-whitespace character.")
        sources = [torch.tensor([self.lookup.get(t, UNK) for t in row[:self.config.max_source]])
                   for row in tokens]
        lengths = torch.tensor([len(row) for row in sources])
        source = pad_sequence(sources, batch_first=True, padding_value=PAD).to(self.device)
        generated = self.model.generate(source, lengths, self.config.max_steps)
        results = []
        for row, used, ids in zip(tokens, lengths.tolist(), generated):
            ended = EOS in ids
            words = ids[:ids.index(EOS)] if ended else ids
            results.append({
                "summary": detokenize([self.words[i] for i in words]),
                "stop_reason": "end_token" if ended else "step_limit",
                "output_steps": len(words) + int(ended),
                "input_tokens": len(row), "used_tokens": used, "truncated": used < len(row),
            })
        return results

    def summarize(self, text):
        return self.summarize_batch([text])[0]
