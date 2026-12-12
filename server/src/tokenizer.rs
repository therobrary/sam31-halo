use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct ClipTokenizer {
    byte_encoder: [char; 256],
    encoder: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    cache: HashMap<String, Vec<String>>,
    bos_id: i32,
    eos_id: i32,
}

impl ClipTokenizer {
    pub fn from_merges_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        let mut byte_encoder = ['\0'; 256];
        let mut init_bs: Vec<u8> = Vec::new();
        for b in b'!'..=b'~' {
            init_bs.push(b);
        }
        for b in 0xA1u8..=0xACu8 {
            init_bs.push(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            init_bs.push(b);
        }
        let mut is_init = [false; 256];
        for &b in &init_bs {
            is_init[b as usize] = true;
            byte_encoder[b as usize] = b as char;
        }
        let mut extra = 0u32;
        for b in 0..=255u8 {
            if !is_init[b as usize] {
                init_bs.push(b);
                byte_encoder[b as usize] = char::from_u32(256 + extra).unwrap();
                extra += 1;
            }
        }

        // Reproduce SimpleTokenizer: merges[1 : 49152 - 256 - 2 + 1]
        let merge_limit = 49152 - 256 - 2;
        let merges: Vec<(String, String)> = raw
            .lines()
            .skip(1)
            .take(merge_limit)
            .filter_map(|line| {
                let mut it = line.split_whitespace();
                let a = it.next()?;
                let b = it.next()?;
                Some((a.to_string(), b.to_string()))
            })
            .collect();

        let mut vocab: Vec<String> = Vec::with_capacity(49408);
        for &b in &init_bs {
            vocab.push(byte_encoder[b as usize].to_string());
        }
        for &b in &init_bs {
            vocab.push(format!("{}</w>", byte_encoder[b as usize]));
        }
        let mut bpe_ranks = HashMap::with_capacity(merges.len());
        for (rank, (a, b)) in merges.iter().enumerate() {
            vocab.push(format!("{a}{b}"));
            bpe_ranks.insert((a.clone(), b.clone()), rank);
        }
        vocab.push("<start_of_text>".to_string());
        vocab.push("<end_of_text>".to_string());

        let mut encoder = HashMap::with_capacity(vocab.len());
        for (idx, tok) in vocab.into_iter().enumerate() {
            encoder.insert(tok, idx as i32);
        }
        let bos_id = *encoder.get("<start_of_text>").unwrap();
        let eos_id = *encoder.get("<end_of_text>").unwrap();

        Ok(Self {
            byte_encoder,
            encoder,
            bpe_ranks,
            cache: HashMap::new(),
            bos_id,
            eos_id,
        })
    }

    fn bpe(&mut self, token: &str) -> Vec<String> {
        if let Some(cached) = self.cache.get(token) {
            return cached.clone();
        }
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = if chars.len() == 1 {
            vec![format!("{}</w>", chars[0])]
        } else {
            let mut w: Vec<String> = chars[..chars.len() - 1]
                .iter()
                .map(|c| c.to_string())
                .collect();
            w.push(format!("{}</w>", chars[chars.len() - 1]));
            w
        };

        while word.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..word.len() - 1 {
                let pair = (word[i].clone(), word[i + 1].clone());
                if let Some(&r) = self.bpe_ranks.get(&pair) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = Some(pair);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    new_word.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
        }
        self.cache.insert(token.to_string(), word.clone());
        word
    }

    fn split_clip_tokens(text: &str) -> Vec<String> {
        // Matches CLIP pattern: 's|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+
        let cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let bytes = cleaned.as_str();
        let mut out = Vec::new();
        let mut chars = bytes.char_indices().peekable();
        let contractions = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

        while let Some(&(start, ch)) = chars.peek() {
            if ch.is_whitespace() {
                chars.next();
                continue;
            }
            let rest = &bytes[start..];
            if let Some(&c) = contractions.iter().find(|&&p| rest.starts_with(p)) {
                out.push(c.to_string());
                for _ in 0..c.chars().count() {
                    chars.next();
                }
                continue;
            }
            if ch.is_alphabetic() {
                let mut end = start;
                while let Some(&(idx, c2)) = chars.peek() {
                    if c2.is_alphabetic() {
                        end = idx + c2.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push(bytes[start..end].to_string());
            } else if ch.is_numeric() {
                chars.next();
                out.push(ch.to_string());
            } else {
                let mut end = start;
                while let Some(&(idx, c2)) = chars.peek() {
                    if !c2.is_whitespace() && !c2.is_alphabetic() && !c2.is_numeric() {
                        end = idx + c2.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push(bytes[start..end].to_string());
            }
        }
        out
    }

    pub fn encode_32(&mut self, text: &str) -> [i32; 32] {
        let mut ids = [0i32; 32];
        ids[0] = self.bos_id;
        let mut pos = 1usize;

        for word in Self::split_clip_tokens(text) {
            let mut mapped = String::new();
            for &b in word.as_bytes() {
                mapped.push(self.byte_encoder[b as usize]);
            }
            for bpe_tok in self.bpe(&mapped) {
                if let Some(&id) = self.encoder.get(&bpe_tok) {
                    if pos >= 31 {
                        break;
                    }
                    ids[pos] = id;
                    pos += 1;
                }
            }
            if pos >= 31 {
                break;
            }
        }
        ids[pos.min(31)] = self.eos_id;
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clip_reference_tokens() {
        let p = Path::new("/work/quant_models/merges.txt");
        if !p.exists() {
            return;
        }
        let mut tok = ClipTokenizer::from_merges_file(p).unwrap();
        let expected: [(&str, &[i32]); 10] = [
            ("truck", &[49406, 4629, 49407]),
            ("tire", &[49406, 9362, 49407]),
            ("person", &[49406, 2533, 49407]),
            ("cat", &[49406, 2368, 49407]),
            ("eye", &[49406, 3272, 49407]),
            ("nose", &[49406, 8231, 49407]),
            ("mountain", &[49406, 3965, 49407]),
            ("lake", &[49406, 2553, 49407]),
            ("tree", &[49406, 2677, 49407]),
            ("a red pickup truck", &[49406, 320, 736, 15382, 4629, 49407]),
        ];
        for (text, exp) in expected {
            let ids = tok.encode_32(text);
            assert_eq!(&ids[..exp.len()], exp, "token mismatch for {text}");
            assert!(ids[exp.len()..].iter().all(|&v| v == 0));
        }
    }
}
