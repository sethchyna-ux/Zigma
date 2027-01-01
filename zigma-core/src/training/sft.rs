//! Assistant-masked Supervised Fine-Tuning (SFT) dataset loader.
//!
//! Formats chat/instruction JSONL rows into fixed-length token windows where
//! prompt / `User:` positions carry `IGNORE_INDEX` (`-100`) targets and only
//! `Assistant:` response tokens (plus trailing turn delimiter) contribute to
//! cross-entropy loss.

use crate::training::autodiff::IGNORE_INDEX;
use crate::training::tokenizer::Tokenizer;
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// A single pre-tokenized SFT window aligned for next-token prediction:
/// `inputs[i]` predicts `masked_targets[i]` (or `IGNORE_INDEX` if masked).
#[derive(Debug, Clone)]
pub struct SftExample {
    pub inputs: Vec<u32>,
    pub masked_targets: Vec<i64>,
    pub unmasked_tokens: usize,
}

/// In-memory cycling SFT dataset for assistant-only masked training.
#[derive(Debug, Clone)]
pub struct SftDataset {
    examples: Vec<SftExample>,
    cursor: usize,
}

impl SftDataset {
    /// Loads a JSONL file supporting:
    /// - `{"prompt": "...", "response": "..."}`
    /// - `{"instruction": "...", "input": "...", "output": "..."}`
    /// - `{"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}`
    pub fn from_jsonl_file(
        path: &Path,
        tokenizer: &dyn Tokenizer,
        seq_len: usize,
        pad_token_id: u32,
    ) -> Result<Self, String> {
        if seq_len == 0 {
            return Err("SFT seq_len must be > 0".into());
        }
        let file = File::open(path)
            .map_err(|err| format!("Failed to open SFT JSONL {}: {err}", path.display()))?;
        let reader = BufReader::new(file);
        let mut examples = Vec::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|err| {
                format!(
                    "Failed reading SFT JSONL {} line {}: {err}",
                    path.display(),
                    line_idx + 1
                )
            })?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(trimmed).map_err(|err| {
                format!(
                    "Invalid JSON in {} line {}: {err}",
                    path.display(),
                    line_idx + 1
                )
            })?;
            if let Some(ex) = build_sft_example(&row, tokenizer, seq_len, pad_token_id) {
                examples.push(ex);
            }
        }
        if examples.is_empty() {
            return Err(format!(
                "No valid assistant-masked SFT examples found in {}",
                path.display()
            ));
        }
        Ok(Self {
            examples,
            cursor: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    pub fn total_unmasked_tokens(&self) -> usize {
        self.examples.iter().map(|e| e.unmasked_tokens).sum()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn seek(&mut self, cursor: usize) {
        self.cursor = cursor;
    }

    /// Returns the next `(inputs, masked_targets)` pair, cycling through the dataset.
    pub fn next_example(&mut self) -> (&[u32], &[i64]) {
        let idx = self.cursor % self.examples.len();
        self.cursor = self.cursor.wrapping_add(1);
        let ex = &self.examples[idx];
        (&ex.inputs, &ex.masked_targets)
    }
}

fn extract_turns(row: &Value) -> Vec<(bool, String)> {
    // Returns `(is_assistant, formatted_segment)` pairs in order.
    if let Some(messages) = row.get("messages").and_then(Value::as_array) {
        let mut turns = Vec::new();
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            let content = msg
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if content.is_empty() {
                continue;
            }
            match role {
                "system" => turns.push((false, format!("System: {content}\n"))),
                "user" => turns.push((false, format!("User: {content}\nAssistant: "))),
                "assistant" => turns.push((true, format!("{content}\n\n"))),
                _ => {}
            }
        }
        return turns;
    }

    if let (Some(prompt), Some(response)) = (
        row.get("prompt").and_then(Value::as_str),
        row.get("response").and_then(Value::as_str),
    ) {
        let p = prompt.trim();
        let r = response.trim();
        if !p.is_empty() && !r.is_empty() {
            return vec![
                (false, format!("User: {p}\nAssistant: ")),
                (true, format!("{r}\n\n")),
            ];
        }
    }

    if let (Some(instr), Some(output)) = (
        row.get("instruction").and_then(Value::as_str),
        row.get("output").and_then(Value::as_str),
    ) {
        let i = instr.trim();
        let o = output.trim();
        let extra = row
            .get("input")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if !i.is_empty() && !o.is_empty() {
            let user_text = if extra.is_empty() {
                format!("User: {i}\nAssistant: ")
            } else {
                format!("User: {i}\n{extra}\nAssistant: ")
            };
            return vec![(false, user_text), (true, format!("{o}\n\n"))];
        }
    }

    Vec::new()
}

pub fn build_sft_example(
    row: &Value,
    tokenizer: &dyn Tokenizer,
    seq_len: usize,
    pad_token_id: u32,
) -> Option<SftExample> {
    let turns = extract_turns(row);
    if turns.is_empty() {
        return None;
    }

    // Build full token sequence + per-token assistant mask (true = compute loss on predicting this token).
    let mut seq: Vec<u32> = Vec::new();
    let mut is_assistant: Vec<bool> = Vec::new();
    for (assistant, segment) in turns {
        let toks = tokenizer.encode(&segment);
        seq.extend_from_slice(&toks);
        is_assistant.extend(std::iter::repeat_n(assistant, toks.len()));
    }

    // Need at least 2 tokens so we have 1 (input -> target) pair.
    if seq.len() < 2 {
        return None;
    }

    // Build next-token shifted pairs up to `seq_len`.
    let usable_pairs = (seq.len() - 1).min(seq_len);
    let mut inputs = Vec::with_capacity(seq_len);
    let mut masked_targets = Vec::with_capacity(seq_len);
    let mut unmasked_tokens = 0usize;

    for i in 0..usable_pairs {
        inputs.push(seq[i]);
        if is_assistant[i + 1] {
            masked_targets.push(seq[i + 1] as i64);
            unmasked_tokens += 1;
        } else {
            masked_targets.push(IGNORE_INDEX);
        }
    }

    if unmasked_tokens == 0 {
        return None;
    }

    // Pad tail to exact `seq_len` with masked targets.
    while inputs.len() < seq_len {
        inputs.push(pad_token_id);
        masked_targets.push(IGNORE_INDEX);
    }

    Some(SftExample {
        inputs,
        masked_targets,
        unmasked_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::tokenizer::ByteTokenizer;

    #[test]
    fn prompt_response_masks_user_tokens_and_keeps_assistant_targets() {
        let tok = ByteTokenizer;
        let row = serde_json::json!({
            "prompt": "Hi",
            "response": "Hello!"
        });
        let ex = build_sft_example(&row, &tok, 64, 0).expect("valid sft example");
        assert_eq!(ex.inputs.len(), 64);
        assert_eq!(ex.masked_targets.len(), 64);

        let prompt_len = "User: Hi\nAssistant: ".len();
        let resp_len = "Hello!\n\n".len();
        assert_eq!(ex.unmasked_tokens, resp_len);
        // All predictions before the final prompt character (which predicts the first assistant char) are masked.
        for &t in &ex.masked_targets[..prompt_len - 1] {
            assert_eq!(t, IGNORE_INDEX);
        }
        // Assistant target tokens match the exact response bytes.
        let expected_resp: Vec<i64> = b"Hello!\n\n".iter().map(|&b| b as i64).collect();
        assert_eq!(
            &ex.masked_targets[prompt_len - 1..prompt_len - 1 + resp_len],
            expected_resp.as_slice()
        );
        // Trailing padding is masked.
        for &t in &ex.masked_targets[prompt_len - 1 + resp_len..] {
            assert_eq!(t, IGNORE_INDEX);
        }
    }

    #[test]
    fn messages_schema_masks_system_and_user_turns() {
        let tok = ByteTokenizer;
        let row = serde_json::json!({
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4"}
            ]
        });
        let ex = build_sft_example(&row, &tok, 128, 0).expect("valid messages example");
        assert_eq!(ex.unmasked_tokens, "4\n\n".len());
        let unmasked: Vec<u8> = ex
            .masked_targets
            .iter()
            .filter(|&&t| t != IGNORE_INDEX)
            .map(|&t| t as u8)
            .collect();
        assert_eq!(unmasked, b"4\n\n");
    }
}
