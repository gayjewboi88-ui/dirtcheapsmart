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

pub struct Session<'m> {
    ctx: LlamaContext<'m>,
    vocab: LlamaVocab<'m>,
    batch: LlamaBatch<'static>,
    pos: usize,
}

impl<'m> Session<'m> {
    pub fn new(ctx: LlamaContext<'m>, vocab: LlamaVocab<'m>) -> Self {
        let batch = LlamaBatch::new(ctx.n_batch() as usize, 1);
        Self {
            ctx,
            vocab,
            batch,
            pos: 0,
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

    fn reply(&mut self, input: &str, max: usize, interactive: bool) -> Result<()> {
        ensure!(!input.trim().is_empty(), "Enter a non-empty prompt.");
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
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::penalties(self.vocab.n_tokens(), 128, 1.0, 0.0, 1.5),
            LlamaSampler::top_k(20),
            LlamaSampler::temp(0.7),
            LlamaSampler::top_p(0.8, 1),
            LlamaSampler::dist(u32::MAX),
        ]);

        let mut out = io::stdout().lock();
        let mut pending = Vec::new();
        let mut stopped = false;
        for i in 0..max.min(remaining) {
            let token = sampler.sample(&self.ctx, -1);
            if self.vocab.is_eog(token) {
                stopped = true;
                break;
            }
            self.vocab
                .token_to_piece_into(token, &mut pending, false, None);
            flush_text(&mut pending, &mut out)?;
            if interactive || i + 1 < max.min(remaining) {
                self.decode(&[token])?;
            }
        }
        writeln!(out, "{}", String::from_utf8_lossy(&pending))?;
        if !stopped {
            if remaining <= max {
                eprintln!("[context full]");
            } else {
                eprintln!("[reply reached --tokens limit]");
            }
        }
        Ok(())
    }

    pub fn chat(&mut self, prompt: Option<&str>, max: usize) -> Result<()> {
        if let Some(input) = prompt {
            return self.reply(input, max, false);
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
                text => self.reply(text, max, true)?,
            }
        }
        Ok(())
    }

    pub fn benchmark(&mut self) -> Result<()> {
        // Replay exactly the same continuation on both devices. This times
        // one-token decoding plus greedy sampling, independent of early EOS.
        let prompt = self.prompt("Count from one to one hundred.");
        let text = (1..=50)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let continuation = self.vocab.tokenize(text.as_bytes(), false, false);
        ensure!(continuation.len() >= 68, "Unexpected Qwen tokenizer");
        let mut sampler = LlamaSampler::greedy();
        self.decode(&prompt)?;
        for &token in &continuation[..4] {
            self.decode(&[token])?;
            let _ = sampler.sample(&self.ctx, -1);
        }
        let start = Instant::now();
        for &token in &continuation[4..68] {
            self.decode(&[token])?;
            let _ = sampler.sample(&self.ctx, -1);
        }
        let seconds = start.elapsed().as_secs_f64();
        eprintln!(
            "{:.1} tokens/s (64 warm decode steps in {seconds:.2}s)",
            64.0 / seconds
        );
        Ok(())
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
