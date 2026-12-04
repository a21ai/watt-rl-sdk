//! Minimal, zero-dependency, safe JSON parser for `puffer4_mingru` weight files.
//!
//! Handles both the canonical `version: 5` wrapper (`{"version":5,"unified":{...}}`)
//! and flat weight objects, with either flat (`[f32]`) or nested (`[[f32]]`) matrices.

use crate::policy::PolicyError;

pub(crate) struct ParsedMinGruJson {
    pub frames_seen: u64,
    pub obs_dim: usize,
    pub hidden: usize,
    pub num_layers: usize,
    pub num_actions: usize,
    pub w_enc: Vec<f32>,
    pub w_mingru: Vec<Vec<f32>>,
    pub w_dec: Vec<f32>,
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> PolicyError {
        PolicyError::Parse(format!("{} (at byte {})", msg.into(), self.pos))
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<(), PolicyError> {
        self.skip_ws();
        match self.src.get(self.pos) {
            Some(&b) if b == byte => {
                self.pos += 1;
                Ok(())
            }
            Some(&b) => Err(self.err(format!(
                "expected '{}', found '{}'",
                byte as char, b as char
            ))),
            None => Err(self.err(format!("unexpected EOF expecting '{}'", byte as char))),
        }
    }

    fn parse_string(&mut self) -> Result<String, PolicyError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err(self.err("unterminated escape sequence"));
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.src.len() {
                                return Err(self.err("incomplete \\u escape"));
                            }
                            let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
                                .map_err(|_| self.err("invalid UTF-8 in \\u escape"))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| self.err("invalid hex in \\u escape"))?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(self.err(format!("invalid escape '\\{}'", other as char)))
                        }
                    }
                }
                _ => {
                    // Preserve UTF-8 sequences cleanly.
                    let start = self.pos - 1;
                    while self.pos < self.src.len()
                        && self.src[self.pos] != b'"'
                        && self.src[self.pos] != b'\\'
                    {
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.src[start..self.pos])
                        .map_err(|_| self.err("invalid UTF-8 in string"))?;
                    out.push_str(chunk);
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_number_slice(&mut self) -> Result<&'a str, PolicyError> {
        self.skip_ws();
        let start = self.pos;
        if self.pos < self.src.len() && self.src[self.pos] == b'-' {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == digits_start {
            return Err(self.err("expected number"));
        }
        if self.pos < self.src.len() && self.src[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.src.len() && matches!(self.src[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.src.len() && matches!(self.src[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 number"))
    }

    fn parse_f32(&mut self) -> Result<f32, PolicyError> {
        let s = self.parse_number_slice()?;
        s.parse::<f32>()
            .map_err(|e| self.err(format!("invalid f32 '{s}': {e}")))
    }

    fn parse_u64(&mut self) -> Result<u64, PolicyError> {
        let s = self.parse_number_slice()?;
        s.parse::<u64>()
            .map_err(|e| self.err(format!("invalid u64 '{s}': {e}")))
    }

    fn parse_usize(&mut self) -> Result<usize, PolicyError> {
        let v = self.parse_u64()?;
        usize::try_from(v).map_err(|_| self.err("usize overflow"))
    }

    /// Parse a flat or arbitrarily nested array of numbers into a flat `Vec<f32>`.
    fn parse_flat_f32_array(&mut self, out: &mut Vec<f32>) -> Result<(), PolicyError> {
        self.expect(b'[')?;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            match self.peek() {
                Some(b'[') => self.parse_flat_f32_array(out)?,
                Some(_) => out.push(self.parse_f32()?),
                None => return Err(self.err("unexpected EOF inside float array")),
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(self.err("expected ',' or ']' in float array")),
            }
        }
    }

    /// Parse `w_mingru`: an outer array with one element per layer (each flat or nested).
    fn parse_mingru_layers(&mut self) -> Result<Vec<Vec<f32>>, PolicyError> {
        self.expect(b'[')?;
        let mut layers = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(layers);
        }
        loop {
            let mut layer = Vec::new();
            self.parse_flat_f32_array(&mut layer)?;
            layers.push(layer);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(layers);
                }
                _ => return Err(self.err("expected ',' or ']' in w_mingru")),
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), PolicyError> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or '}' while skipping object")),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or ']' while skipping array")),
                    }
                }
            }
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.parse_number_slice()?;
                Ok(())
            }
            Some(b) => Err(self.err(format!("unexpected token '{}'", b as char))),
            None => Err(self.err("unexpected EOF")),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), PolicyError> {
        self.skip_ws();
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err(format!(
                "expected literal '{}'",
                std::str::from_utf8(lit).unwrap_or("?")
            )))
        }
    }

    fn parse_block(&mut self, acc: &mut BlockFields) -> Result<(), PolicyError> {
        self.expect(b'{')?;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let key = self.parse_string()?;
            self.expect(b':')?;
            match key.as_str() {
                "version" => acc.version = Some(self.parse_u64()? as u32),
                "frames_seen" => acc.frames_seen = self.parse_u64()?,
                "obs_dim" => acc.obs_dim = Some(self.parse_usize()?),
                "hidden" => acc.hidden = Some(self.parse_usize()?),
                "num_layers" => acc.num_layers = Some(self.parse_usize()?),
                "num_actions" => acc.num_actions = Some(self.parse_usize()?),
                "w_enc" => {
                    let mut v = Vec::new();
                    self.parse_flat_f32_array(&mut v)?;
                    acc.w_enc = Some(v);
                }
                "w_dec" => {
                    let mut v = Vec::new();
                    self.parse_flat_f32_array(&mut v)?;
                    acc.w_dec = Some(v);
                }
                "w_mingru" => {
                    acc.w_mingru = Some(self.parse_mingru_layers()?);
                }
                "unified" => {
                    if self.peek() == Some(b'n') {
                        self.expect_literal(b"null")?;
                    } else {
                        self.parse_block(acc)?;
                    }
                }
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(self.err("expected ',' or '}' in policy JSON object")),
            }
        }
    }
}

#[derive(Default)]
struct BlockFields {
    version: Option<u32>,
    frames_seen: u64,
    obs_dim: Option<usize>,
    hidden: Option<usize>,
    num_layers: Option<usize>,
    num_actions: Option<usize>,
    w_enc: Option<Vec<f32>>,
    w_mingru: Option<Vec<Vec<f32>>>,
    w_dec: Option<Vec<f32>>,
}

pub(crate) fn parse_mingru_json(text: &str) -> Result<ParsedMinGruJson, PolicyError> {
    let mut p = Parser::new(text);
    let mut acc = BlockFields::default();
    p.parse_block(&mut acc)?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(p.err("trailing characters after JSON object"));
    }

    if let Some(v) = acc.version {
        if v != 5 {
            return Err(PolicyError::UnsupportedVersion(v));
        }
    }

    Ok(ParsedMinGruJson {
        frames_seen: acc.frames_seen,
        obs_dim: acc
            .obs_dim
            .ok_or_else(|| PolicyError::Parse("missing field 'obs_dim'".into()))?,
        hidden: acc
            .hidden
            .ok_or_else(|| PolicyError::Parse("missing field 'hidden'".into()))?,
        num_layers: acc
            .num_layers
            .ok_or_else(|| PolicyError::Parse("missing field 'num_layers'".into()))?,
        num_actions: acc
            .num_actions
            .ok_or_else(|| PolicyError::Parse("missing field 'num_actions'".into()))?,
        w_enc: acc
            .w_enc
            .ok_or_else(|| PolicyError::Parse("missing field 'w_enc'".into()))?,
        w_mingru: acc
            .w_mingru
            .ok_or_else(|| PolicyError::Parse("missing field 'w_mingru'".into()))?,
        w_dec: acc
            .w_dec
            .ok_or_else(|| PolicyError::Parse("missing field 'w_dec'".into()))?,
    })
}

/// Zero-dependency JSON parser for `PolicyV6` (`MultiHeadPolicy`) exported from PyTorch / CUDA.
///
/// Expected schema (flat or nested weight arrays; biases & value head optional, defaulting to 0):
/// ```json
/// {
///   "obs_dim": 88, "hidden": 96, "num_layers": 2,
///   "enc_w": [...], "enc_b": [...],
///   "layers_w": [[...], [...]], "layers_bias": [[...], [...]],
///   "heads": [
///     {"name": "voice", "kind": "binary_sigmoid", "num_actions": 1, "weight": [...], "bias": [...]}
///   ],
///   "value_w": [...], "value_b": 0.0
/// }
/// ```
pub(crate) fn parse_multihead_json(
    text: &str,
) -> Result<crate::multihead::MultiHeadPolicy, PolicyError> {
    use crate::multihead::{DecisionHead, HeadKind, MultiHeadPolicy};

    let mut p = Parser::new(text);
    p.expect(b'{')?;
    let mut obs_dim = None;
    let mut hidden = None;
    let mut num_layers = None;
    let mut enc_w = None;
    let mut enc_b = None;
    let mut layers_w = None;
    let mut layers_bias = None;
    struct RawHead {
        name: String,
        kind: HeadKind,
        num_actions: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    }
    let mut raw_heads: Vec<RawHead> = Vec::new();
    let mut value_w = Vec::new();
    let mut value_b = 0.0f32;

    let parse_vec = |p: &mut Parser<'_>| -> Result<Vec<f32>, PolicyError> {
        let mut v = Vec::new();
        p.parse_flat_f32_array(&mut v)?;
        Ok(v)
    };

    if p.peek() != Some(b'}') {
        loop {
            let key = p.parse_string()?;
            p.expect(b':')?;
            match key.as_str() {
                "obs_dim" => obs_dim = Some(p.parse_usize()?),
                "hidden" => hidden = Some(p.parse_usize()?),
                "num_layers" => num_layers = Some(p.parse_usize()?),
                "enc_w" | "w_enc" => enc_w = Some(parse_vec(&mut p)?),
                "enc_b" | "b_enc" => enc_b = Some(parse_vec(&mut p)?),
                "layers_w" | "w_mingru" => layers_w = Some(p.parse_mingru_layers()?),
                "layers_bias" | "b_mingru" => layers_bias = Some(p.parse_mingru_layers()?),
                "value_w" | "w_val" => value_w = parse_vec(&mut p)?,
                "value_b" | "b_val" => value_b = p.parse_f32()?,
                "heads" => {
                    p.expect(b'[')?;
                    if p.peek() != Some(b']') {
                        loop {
                            p.expect(b'{')?;
                            let mut h_name = None;
                            let mut h_kind = HeadKind::Discrete;
                            let mut h_nact = None;
                            let mut h_w = None;
                            let mut h_b = None;
                            if p.peek() != Some(b'}') {
                                loop {
                                    let hk = p.parse_string()?;
                                    p.expect(b':')?;
                                    match hk.as_str() {
                                        "name" => h_name = Some(p.parse_string()?),
                                        "kind" => {
                                            let ks = p.parse_string()?;
                                            h_kind = match ks.as_str() {
                                                "discrete" | "Discrete" => HeadKind::Discrete,
                                                "binary_sigmoid" | "sigmoid" | "BinarySigmoid" => {
                                                    HeadKind::BinarySigmoid
                                                }
                                                "continuous" | "regression" | "Continuous" => {
                                                    HeadKind::Continuous
                                                }
                                                "listwise" | "Listwise" => HeadKind::Listwise,
                                                _ => {
                                                    return Err(PolicyError::Parse(format!(
                                                        "unknown head kind '{ks}'"
                                                    )));
                                                }
                                            };
                                        }
                                        "num_actions" | "out_dim" => {
                                            h_nact = Some(p.parse_usize()?)
                                        }
                                        "weight" | "w" => h_w = Some(parse_vec(&mut p)?),
                                        "bias" | "b" => h_b = Some(parse_vec(&mut p)?),
                                        _ => p.skip_value()?,
                                    }
                                    match p.peek() {
                                        Some(b',') => p.pos += 1,
                                        Some(b'}') => {
                                            p.pos += 1;
                                            break;
                                        }
                                        _ => {
                                            return Err(p.err("expected ',' or '}' in head object"));
                                        }
                                    }
                                }
                            } else {
                                p.pos += 1;
                            }
                            raw_heads.push(RawHead {
                                name: h_name.ok_or_else(|| {
                                    PolicyError::Parse("head missing 'name'".into())
                                })?,
                                kind: h_kind,
                                num_actions: h_nact.ok_or_else(|| {
                                    PolicyError::Parse("head missing 'num_actions'".into())
                                })?,
                                weight: h_w.ok_or_else(|| {
                                    PolicyError::Parse("head missing 'weight'".into())
                                })?,
                                bias: h_b,
                            });
                            match p.peek() {
                                Some(b',') => p.pos += 1,
                                Some(b']') => {
                                    p.pos += 1;
                                    break;
                                }
                                _ => return Err(p.err("expected ',' or ']' in heads array")),
                            }
                        }
                    } else {
                        p.pos += 1;
                    }
                }
                _ => p.skip_value()?,
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err(p.err("expected ',' or '}' in MultiHeadPolicy JSON")),
            }
        }
    } else {
        p.pos += 1;
    }
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(p.err("trailing characters after MultiHeadPolicy JSON object"));
    }

    let obs_dim = obs_dim.ok_or_else(|| PolicyError::Parse("missing 'obs_dim'".into()))?;
    let hidden = hidden.ok_or_else(|| PolicyError::Parse("missing 'hidden'".into()))?;
    let layers_w = layers_w.ok_or_else(|| PolicyError::Parse("missing 'layers_w'".into()))?;
    let num_layers = num_layers.unwrap_or(layers_w.len());
    let enc_w = enc_w.ok_or_else(|| PolicyError::Parse("missing 'enc_w'".into()))?;
    let enc_b = enc_b.unwrap_or_else(|| vec![0.0; hidden]);
    let layers_bias = layers_bias.unwrap_or_else(|| vec![vec![0.0; 3 * hidden]; num_layers]);

    let mut heads = Vec::with_capacity(raw_heads.len());
    for h in raw_heads {
        let bias = h.bias.unwrap_or_else(|| vec![0.0; h.num_actions]);
        heads.push(DecisionHead::with_kind(
            h.name,
            h.kind,
            h.num_actions,
            hidden,
            h.weight,
            bias,
        )?);
    }

    MultiHeadPolicy::new(
        obs_dim,
        hidden,
        num_layers,
        enc_w,
        enc_b,
        layers_w,
        layers_bias,
        heads,
        value_w,
        value_b,
    )
}

/// Zero-dependency parser for OpenAI-compatible `POST /v1/embeddings` JSON responses:
/// `{"data": [{"index": 0, "embedding": [f32, ...]}, ...]}`.
pub(crate) fn parse_embeddings_response_json(text: &str) -> Result<Vec<Vec<f32>>, PolicyError> {
    let mut p = Parser::new(text);
    p.expect(b'{')?;
    let mut items: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut fallback_idx = 0usize;

    if p.peek() != Some(b'}') {
        loop {
            let key = p.parse_string()?;
            p.expect(b':')?;
            if key == "data" {
                p.expect(b'[')?;
                if p.peek() != Some(b']') {
                    loop {
                        p.expect(b'{')?;
                        let mut idx = fallback_idx;
                        let mut emb: Option<Vec<f32>> = None;
                        if p.peek() != Some(b'}') {
                            loop {
                                let dk = p.parse_string()?;
                                p.expect(b':')?;
                                match dk.as_str() {
                                    "index" => idx = p.parse_usize()?,
                                    "embedding" => {
                                        let mut v = Vec::new();
                                        p.parse_flat_f32_array(&mut v)?;
                                        emb = Some(v);
                                    }
                                    _ => p.skip_value()?,
                                }
                                match p.peek() {
                                    Some(b',') => p.pos += 1,
                                    Some(b'}') => {
                                        p.pos += 1;
                                        break;
                                    }
                                    _ => return Err(p.err("expected ',' or '}' in data item")),
                                }
                            }
                        } else {
                            p.pos += 1;
                        }
                        items.push((
                            idx,
                            emb.ok_or_else(|| {
                                PolicyError::Parse("embedding item missing 'embedding'".into())
                            })?,
                        ));
                        fallback_idx += 1;
                        match p.peek() {
                            Some(b',') => p.pos += 1,
                            Some(b']') => {
                                p.pos += 1;
                                break;
                            }
                            _ => return Err(p.err("expected ',' or ']' in data array")),
                        }
                    }
                } else {
                    p.pos += 1;
                }
            } else {
                p.skip_value()?;
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    break;
                }
                _ => return Err(p.err("expected ',' or '}' in embeddings response")),
            }
        }
    } else {
        p.pos += 1;
    }
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(p.err("trailing characters after embeddings response"));
    }

    items.sort_by_key(|(idx, _)| *idx);
    Ok(items.into_iter().map(|(_, v)| v).collect())
}
