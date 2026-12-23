use anyhow::{Result, ensure};
use llama_cpp_2::{
    context::LlamaContext, llama_batch::LlamaBatch, sampling::LlamaSampler, token::LlamaToken,
    vocab::LlamaVocab,
};
use std::io::{self, Write};
use std::time::Instant;

// Match the checkpoint's text-only chat_template.jinja with thinking disabled.
// Parse control tokens only in these wrappers, never inside the user's text.
const FIRST: &[u8] = b"<|im_start|>user\n";
const NEXT: &[u8] = b"<|im_end|>\n<|im_start|>user\n";
const ASSISTANT: &[u8] = b"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

// Scan the scores directly. Constructing 248,320 (id, score, probability)
// records for every greedy token costs several MB of extra memory traffic.
fn greedy_token(logits: &[f32]) -> Result<LlamaToken> {
    let mut best = f32::NEG_INFINITY;
    let mut id = 0;
    for (i, &value) in logits.iter().enumerate() {
        if value > best {
            best = value;
            id = i;
        }
    }
    ensure!(best.is_finite(), "No valid token scores from the model");
    Ok(LlamaToken::new(id as i32))
}

pub const DRAFT: usize = 7;

// A recent occurrence of the same suffix can predict copied text or code.
// Limit both the search window and the number of tokens to verify.
fn propose(history: &[LlamaToken], remaining: usize) -> Vec<LlamaToken> {
    let history = &history[history.len().saturating_sub(4096)..];
    for n in (3..=8.min(history.len().saturating_sub(1))).rev() {
        let suffix = &history[history.len() - n..];
        if let Some(i) = history[..history.len() - 1]
            .windows(n)
            .rposition(|w| w == suffix)
        {
            let rest = &history[i + n..];
            return rest[..rest.len().min(remaining).min(DRAFT)].to_vec();
        }
    }
    Vec::new()
}

pub struct Session<'m> {
    ctx: LlamaContext<'m>,
    vocab: LlamaVocab<'m>,
    batch: LlamaBatch<'static>,
    pos: usize,
    lookahead: bool,
}

impl<'m> Session<'m> {
    pub fn new(ctx: LlamaContext<'m>, vocab: LlamaVocab<'m>, lookahead: bool) -> Self {
        let batch = LlamaBatch::new(ctx.n_batch() as usize, 1);
        Self {
            ctx,
            vocab,
            batch,
            pos: 0,
            lookahead,
        }
    }

    fn reset(&mut self) {
        self.ctx.clear_kv_cache();
        self.pos = 0;
    }

    fn prompt(&self, input: &str) -> Vec<LlamaToken> {
        let prefix = if self.pos == 0 { FIRST } else { NEXT };
        let mut tokens = self.vocab.tokenize(prefix, false, true);
        self.vocab
            .tokenize_into(input.as_bytes(), &mut tokens, false, false);
        self.vocab
            .tokenize_into(ASSISTANT, &mut tokens, false, true);
        tokens
    }

    // Retain the state of the conversation and batch only new tokens. The
    // sampler needs logits for the last token, even for a multi-batch prompt.
    fn decode(&mut self, tokens: &[LlamaToken]) -> Result<()> {
        let mut chunks = tokens.chunks(self.ctx.n_batch() as usize).peekable();
        while let Some(chunk) = chunks.next() {
            self.batch.clear();
            for (i, &token) in chunk.iter().enumerate() {
                let last = chunks.peek().is_none() && i + 1 == chunk.len();
                self.batch.add(token, (self.pos + i) as i32, &[0], last)?;
            }
            self.ctx.decode(&mut self.batch)?;
            self.pos += chunk.len();
        }
        Ok(())
    }

    // Decode the known token and candidate continuation in one batch. Only
    // expose a candidate after the previous position's logits confirm it.
    // On mismatch, discard the unconfirmed suffix in both attention caches.
    fn verify(&mut self, token: LlamaToken, draft: &[LlamaToken]) -> Result<(usize, LlamaToken)> {
        self.batch.clear();
        self.batch.add(token, self.pos as i32, &[0], true)?;
        for (i, &candidate) in draft.iter().enumerate() {
            self.batch
                .add(candidate, (self.pos + i + 1) as i32, &[0], true)?;
        }
        self.ctx.decode(&mut self.batch)?;
        let mut accepted = 0;
        let next = loop {
            let predicted = greedy_token(self.ctx.get_logits_ith(accepted as i32))?;
            if draft.get(accepted) != Some(&predicted) {
                break predicted;
            }
            accepted += 1;
        };
        self.pos += 1 + accepted;
        if accepted != draft.len() {
            ensure!(
                self.ctx
                    .clear_kv_cache_seq(Some(0), Some(self.pos as u32), None)?,
                "Model could not roll back rejected tokens. Retry without --lookahead."
            );
        }
        Ok((accepted, next))
    }

    fn reply(
        &mut self,
        input: &str,
        max: usize,
        interactive: bool,
        greedy: bool,
        stats: bool,
    ) -> Result<()> {
        ensure!(!input.trim().is_empty(), "Enter a non-empty prompt.");
        let start = Instant::now();
        let prompt = self.prompt(input);
        let remaining = (self.ctx.n_ctx() as usize).saturating_sub(self.pos + prompt.len());
        if remaining == 0 && interactive {
            eprintln!("Not enough context. Try /reset or a shorter message.");
            return Ok(());
        }
        ensure!(
            remaining > 0,
            "Prompt too long. Shorten it or increase --context."
        );
        self.decode(&prompt)?;
        let mut sampler = (!greedy && !self.lookahead).then(|| {
            LlamaSampler::chain_simple([
                LlamaSampler::penalties(self.vocab.n_tokens(), 128, 1.0, 0.0, 1.5),
                LlamaSampler::top_k(20),
                LlamaSampler::temp(0.7),
                LlamaSampler::top_p(0.8, 1),
                LlamaSampler::dist(u32::MAX),
            ])
        });
        let mut count = 0;
        let mut first = None;
        let mut last = start;
        let mut out = io::stdout().lock();
        let mut pending = Vec::new();
        let mut stopped = false;
        let limit = max.min(remaining);
        let mut history = prompt;
        let mut verified = 0;
        let mut proposed = 0;
        let mut next = None;
        while count < limit {
            let token = match (&mut sampler, next.take()) {
                (_, Some(token)) => token,
                (Some(sampler), _) => sampler.sample(&self.ctx, -1),
                _ => greedy_token(self.ctx.get_logits_ith(-1))?,
            };
            if self.vocab.is_eog(token) {
                stopped = true;
                break;
            }
            self.vocab
                .token_to_piece_into(token, &mut pending, false, None);
            flush_text(&mut pending, &mut out)?;
            count += 1;
            last = Instant::now();
            first.get_or_insert(last);
            if !interactive && count == limit {
                break;
            }
            if self.lookahead && count < limit {
                history.push(token);
                let candidates = propose(&history, limit - count);
                let length = candidates
                    .iter()
                    .take_while(|&&t| !self.vocab.is_control(t) && !self.vocab.is_eog(t))
                    .count();
                if length > 0 {
                    let (accepted, following) = self.verify(token, &candidates[..length])?;
                    next = Some(following);
                    proposed += length;
                    verified += accepted;
                    if accepted > 0 {
                        for &t in &candidates[..accepted] {
                            self.vocab.token_to_piece_into(t, &mut pending, false, None);
                        }
                        flush_text(&mut pending, &mut out)?;
                        count += accepted;
                        last = Instant::now();
                        history.extend_from_slice(&candidates[..accepted]);
                    }
                    continue;
                }
            }
            self.decode(&[token])?;
        }
        writeln!(out, "{}", String::from_utf8_lossy(&pending))?;
        if stats && let Some(first) = first {
            let ms = first.duration_since(start).as_secs_f64() * 1000.0;
            if count > 1 {
                let speed = (count - 1) as f64 / last.duration_since(first).as_secs_f64();
                eprintln!("{count} tokens · first in {ms:.0} ms · {speed:.1} tokens/s after first");
            } else {
                eprintln!("1 token · first in {ms:.0} ms");
            }
        }
        if stats && self.lookahead {
            eprintln!("Lookahead · {verified}/{proposed} draft tokens accepted");
        }
        if !stopped {
            if remaining <= max {
                eprintln!("[context full]");
            } else {
                eprintln!("[reply reached --tokens limit]");
            }
        }
        Ok(())
    }

    pub fn chat(
        &mut self,
        prompt: Option<&str>,
        max: usize,
        greedy: bool,
        stats: bool,
    ) -> Result<()> {
        if let Some(input) = prompt {
            return self.reply(input, max, false, greedy, stats);
        }
        eprintln!("Qwen3.5-0.8B · /reset clears history · /quit exits");
        loop {
            eprint!("> ");
            let mut line = String::new();
            if io::stdin().read_line(&mut line)? == 0 {
                break;
            }
            match line.trim() {
                "" => continue,
                "/quit" => break,
                "/reset" => self.reset(),
                text => self.reply(text, max, true, greedy, stats)?,
            }
        }
        Ok(())
    }

    pub fn benchmark(&mut self, steps: usize) -> Result<f64> {
        // Replay exactly the same continuation on both devices. This times
        // one-token decoding plus greedy sampling, independent of early EOS.
        let prompt = self.prompt("Count from one to one hundred.");
        let text = (1..=50)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let continuation = self.vocab.tokenize(text.as_bytes(), false, false);
        ensure!(continuation.len() >= 4 + steps, "Unexpected Qwen tokenizer");
        self.decode(&prompt)?;
        for &token in &continuation[..4] {
            self.decode(&[token])?;
            std::hint::black_box(greedy_token(self.ctx.get_logits_ith(-1))?);
        }
        let start = Instant::now();
        for &token in &continuation[4..4 + steps] {
            self.decode(&[token])?;
            std::hint::black_box(greedy_token(self.ctx.get_logits_ith(-1))?);
        }
        let seconds = start.elapsed().as_secs_f64();
        Ok(steps as f64 / seconds)
    }
}

// A UTF-8 character can span multiple tokens. Windows consoles require each
// write to be valid UTF-8, so retain just the incomplete suffix.
fn flush_text(bytes: &mut Vec<u8>, out: &mut impl Write) -> io::Result<()> {
    let end = match std::str::from_utf8(bytes) {
        Err(err) if err.error_len().is_none() => err.valid_up_to(),
        _ => bytes.len(),
    };
    write!(out, "{}", String::from_utf8_lossy(&bytes[..end]))?;
    bytes.drain(..end);
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_uses_first_maximum_and_rejects_invalid_scores() {
        assert_eq!(greedy_token(&[-3.0, -1.0, -1.0, -4.0]).unwrap().0, 1);
        assert!(greedy_token(&[f32::NAN, f32::NEG_INFINITY]).is_err());
    }

    #[test]
    fn draft_is_bounded_and_never_guesses_from_an_unseen_prefix() {
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3].map(LlamaToken::new);
        assert!(propose(&tokens[..3], 8).is_empty());
        assert_eq!(propose(&tokens, 2), tokens[3..5]);
        assert_eq!(propose(&tokens, 9), tokens[3..3 + DRAFT]);
    }

    #[test]
    #[ignore = "requires the released Qwen3.5 GGUF"]
    fn rollback_after_rejected_draft() -> Result<()> {
        use llama_cpp_2::{
            context::params::LlamaContextParams,
            llama_backend::LlamaBackend,
            model::{LlamaModel, params::LlamaModelParams},
        };
        let mut backend = LlamaBackend::init()?;
        backend.void_logs();
        let model = LlamaModel::load_from_file(
            &backend,
            std::env::var_os("DCS_TEST_MODEL").unwrap_or_else(|| crate::MODEL.into()),
            &LlamaModelParams::default()
                .with_devices(&[])?
                .with_n_gpu_layers(0),
        )?;
        let ctx = model.new_context(
            &backend,
            LlamaContextParams::default()
                .with_n_ctx(std::num::NonZeroU32::new(256))
                .with_n_rs_seq(DRAFT as u32)
                .with_n_threads(2)
                .with_n_threads_batch(2),
        )?;
        let mut session = Session::new(ctx, model.vocab(), true);
        let prompt = session.prompt("Count from 1 to 10 in order.");
        session.decode(&prompt)?;
        let mut reference = Vec::new();
        for _ in 0..4 {
            let prediction = greedy_token(session.ctx.get_logits_ith(-1))?;
            reference.push(prediction);
            session.decode(&[prediction])?;
        }

        // Exercise the full rollback window and a partially accepted suffix.
        for n in [0, 1] {
            session.reset();
            session.decode(&prompt)?;
            let mut bad = [LlamaToken::new(0); DRAFT];
            bad[..n].copy_from_slice(&reference[1..1 + n]);
            bad[n] = LlamaToken::new(if reference[n + 1].0 == 0 { 1 } else { 0 });
            let (accepted, next) = session.verify(reference[0], &bad)?;
            assert_eq!(accepted, n);
            assert_eq!(next, reference[n + 1]);
            assert_eq!(session.pos, prompt.len() + 1 + n);
            session.decode(&[next])?;
            assert_eq!(
                greedy_token(session.ctx.get_logits_ith(-1))?,
                reference[n + 2]
            );
        }
        Ok(())
    }

    #[test]
    fn streams_split_utf8_without_replacement_characters() {
        let mut output = Vec::new();
        let mut bytes = vec![b'a', 0xf0, 0x9f];
        flush_text(&mut bytes, &mut output).unwrap();
        assert_eq!(output, b"a");
        bytes.extend([0x8c, 0x8d]);
        flush_text(&mut bytes, &mut output).unwrap();
        assert_eq!(output, "a🌍".as_bytes());
        assert!(bytes.is_empty());
    }
}
