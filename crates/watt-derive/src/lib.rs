//! `#[derive(Event)]` and `#[derive(Category)]` for the Watt project interface (re-exported by
//! the `watt` crate). Zero dependencies: the input is parsed straight from the token stream
//! and the output is generated as source text.
//!
//! ```ignore
//! #[derive(watt::Event)]
//! struct TapeRow<'a> {
//!     #[watt(entity)] thread_id: u64,
//!     #[watt(ts)]     ts_ms: i64,
//!     #[watt(kind)]   kind: Kind,        // a #[derive(watt::Category)] enum
//!     amount: f32,                       // number → symlog slot
//!     channel: Channel,                  // category → one-hot
//!     #[watt(text)]   emb: &'a [i8],     // precomputed embedding
//!     #[watt(group)]  channel_id: u64,   // parent unit: shared memory, candidate sets
//!     #[watt(global)] is_global: bool,   // optional: true marks a project-wide global record
//!     #[watt(target)] p_live: f32,       // on the tape (labels read it), never a model input
//!     #[watt(skip)]   note: String,      // not part of the model input
//! }
//! ```

use proc_macro::{Delimiter, TokenStream, TokenTree};

const P: &str = "::watt::__private";

fn error(msg: &str) -> TokenStream {
    format!("::core::compile_error!({msg:?});")
        .parse()
        .unwrap_or_default()
}

fn is_punct(t: &TokenTree, c: char) -> bool {
    matches!(t, TokenTree::Punct(p) if p.as_char() == c)
}

fn is_ident(t: &TokenTree, s: &str) -> bool {
    matches!(t, TokenTree::Ident(i) if i.to_string() == s)
}

fn stream(tokens: &[TokenTree]) -> String {
    tokens.iter().cloned().collect::<TokenStream>().to_string()
}

/// Skip outer attributes, returning the `#[watt(..)]` flags found.
fn attrs(tokens: &[TokenTree], i: &mut usize) -> Vec<String> {
    let mut flags = Vec::new();
    while *i + 1 < tokens.len() && is_punct(&tokens[*i], '#') {
        let TokenTree::Group(g) = &tokens[*i + 1] else {
            break;
        };
        if g.delimiter() != Delimiter::Bracket {
            break;
        }
        let inner: Vec<TokenTree> = g.stream().into_iter().collect();
        if inner.first().is_some_and(|t| is_ident(t, "watt")) {
            if let Some(TokenTree::Group(args)) = inner.get(1) {
                for t in args.stream() {
                    if let TokenTree::Ident(id) = t {
                        flags.push(id.to_string());
                    }
                }
            }
        }
        *i += 2;
    }
    flags
}

fn skip_vis(tokens: &[TokenTree], i: &mut usize) {
    if tokens.get(*i).is_some_and(|t| is_ident(t, "pub")) {
        *i += 1;
        if let Some(TokenTree::Group(g)) = tokens.get(*i) {
            if g.delimiter() == Delimiter::Parenthesis {
                *i += 1;
            }
        }
    }
}

/// Split at top-level commas, tracking `<..>` depth (`->` does not close).
fn split_commas(tokens: &[TokenTree]) -> Vec<Vec<TokenTree>> {
    let mut out = vec![Vec::new()];
    let mut depth = 0i32;
    let mut prev_dash = false;
    for t in tokens {
        let mut dash = false;
        if let TokenTree::Punct(p) = t {
            match p.as_char() {
                '<' => depth += 1,
                '>' if !prev_dash => depth -= 1,
                ',' if depth == 0 => {
                    out.push(Vec::new());
                    prev_dash = false;
                    continue;
                }
                '-' => dash = true,
                _ => {}
            }
        }
        prev_dash = dash;
        if let Some(last) = out.last_mut() {
            last.push(t.clone());
        }
    }
    out.retain(|v| !v.is_empty());
    out
}

struct Header {
    name: String,
    impl_generics: String,
    ty_generics: String,
    where_clause: String,
    body: Vec<TokenTree>,
    generic: bool,
}

/// `[attrs] [vis] struct|enum Name [<..>] [where ..] { body }`.
fn header(input: TokenStream, keyword: &str) -> Result<Header, String> {
    let tokens: Vec<TokenTree> = input.into_iter().collect();
    let mut i = 0usize;
    attrs(&tokens, &mut i);
    skip_vis(&tokens, &mut i);
    if !tokens.get(i).is_some_and(|t| is_ident(t, keyword)) {
        return Err(format!("expected a {keyword}"));
    }
    i += 1;
    let Some(TokenTree::Ident(name)) = tokens.get(i) else {
        return Err(format!("expected a {keyword} name"));
    };
    let name = name.to_string();
    i += 1;
    let mut generics: Vec<TokenTree> = Vec::new();
    if tokens.get(i).is_some_and(|t| is_punct(t, '<')) {
        let mut depth = 0i32;
        while let Some(t) = tokens.get(i) {
            if is_punct(t, '<') {
                depth += 1;
            } else if is_punct(t, '>') {
                depth -= 1;
            }
            generics.push(t.clone());
            i += 1;
            if depth == 0 {
                break;
            }
        }
    }
    let mut where_tokens = Vec::new();
    let body = loop {
        match tokens.get(i) {
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
                break g.stream().into_iter().collect::<Vec<_>>();
            }
            Some(t) => where_tokens.push(t.clone()),
            None => return Err(format!("expected a {keyword} body with named fields")),
        }
        i += 1;
    };
    let inner = if generics.len() >= 2 {
        &generics[1..generics.len() - 1]
    } else {
        &[][..]
    };
    let params: Vec<String> = split_commas(inner)
        .iter()
        .map(|p| {
            let p: &[TokenTree] = if p.first().is_some_and(|t| is_ident(t, "const")) {
                &p[1..]
            } else {
                p
            };
            let end = p
                .iter()
                .position(|t| is_punct(t, ':') || is_punct(t, '='))
                .unwrap_or(p.len());
            stream(&p[..end])
        })
        .collect();
    Ok(Header {
        name,
        impl_generics: stream(&generics),
        ty_generics: if params.is_empty() {
            String::new()
        } else {
            format!("<{}>", params.join(", "))
        },
        where_clause: stream(&where_tokens),
        body,
        generic: !generics.is_empty(),
    })
}

/// `#[derive(Event)]`: see the crate docs.
#[proc_macro_derive(Event, attributes(watt))]
pub fn derive_event(input: TokenStream) -> TokenStream {
    match event(input) {
        Ok(ts) => ts,
        Err(e) => error(&format!("watt::Event: {e}")),
    }
}

fn event(input: TokenStream) -> Result<TokenStream, String> {
    let h = header(input, "struct")?;
    let (mut entity, mut ts, mut kind, mut text, mut group, mut global) =
        (None, None, None, None, None, None);
    let mut slot: Vec<(String, String, bool)> = Vec::new();
    for field in split_commas(&h.body) {
        let mut i = 0usize;
        let flags = attrs(&field, &mut i);
        skip_vis(&field, &mut i);
        let Some(TokenTree::Ident(name)) = field.get(i) else {
            return Err("only structs with named fields are supported".into());
        };
        let name = name.to_string();
        if !field.get(i + 1).is_some_and(|t| is_punct(t, ':')) {
            return Err(format!("field `{name}`: expected `:`"));
        }
        let ty = stream(&field[i + 2..]);
        let role = match flags.as_slice() {
            [] => None,
            [f] => Some(f.as_str()),
            _ => return Err(format!("field `{name}`: one #[watt(..)] role at most")),
        };
        let target = match role {
            None | Some("target") => {
                slot.push((name, ty, role.is_some()));
                continue;
            }
            Some("skip") => continue,
            Some("entity") => &mut entity,
            Some("ts") => &mut ts,
            Some("kind") => &mut kind,
            Some("text") => &mut text,
            Some("group") => &mut group,
            Some("global") => &mut global,
            Some(other) => {
                return Err(format!(
                    "field `{name}`: unknown #[watt({other})] (entity, ts, kind, text, group, global, target, skip)"
                ))
            }
        };
        if target.is_some() {
            return Err(format!(
                "more than one #[watt({})] field",
                role.unwrap_or("")
            ));
        }
        *target = Some((name, ty));
    }
    let (Some(entity), Some(ts), Some(kind)) = (entity, ts, kind) else {
        return Err("needs #[watt(entity)], #[watt(ts)] and #[watt(kind)] fields".into());
    };
    let field = |t: &str| format!("<{t} as {P}::EventField>");
    let widths: Vec<String> = slot
        .iter()
        .map(|(_, t, _)| format!("{}::WIDTH", field(t)))
        .collect();
    let mut descs = String::new();
    let mut encode = String::new();
    for (k, (n, t, target)) in slot.iter().enumerate() {
        let f = field(t);
        descs.push_str(&format!(
            "{P}::FieldDesc {{ name: {n:?}, ty: {f}::TYPE, width: {f}::WIDTH, variants: {f}::variants, target: {target} }},"
        ));
        let off = if k == 0 {
            String::new()
        } else {
            format!("({})", widths[..k].join(" + "))
        };
        encode.push_str(&format!(
            "{P}::EventField::write(&self.{n}, &mut slot[{off}..{off_end}]);",
            off_end = if k == 0 {
                widths[0].clone()
            } else {
                format!("{off} + {}", widths[k])
            }
        ));
    }
    if slot.is_empty() {
        encode.push_str("let _ = slot;");
    }
    let obs_dim = if widths.is_empty() {
        "0".to_string()
    } else {
        widths.join(" + ")
    };
    let text_fn = match text {
        Some((n, _)) => format!("{P}::EventText::text(&self.{n})"),
        None => "::core::option::Option::None".to_string(),
    };
    let group_fn = match group {
        Some((n, _)) => format!(
            "const GROUP: ::core::option::Option<&'static str> = ::core::option::Option::Some({n:?});
            fn group(&self) -> ::core::option::Option<u64> {{ {P}::EventGroup::group_id(&self.{n}) }}"
        ),
        None => String::new(),
    };
    let global_fn = match global {
        Some((n, _)) => format!("fn global(&self) -> bool {{ self.{n} }}"),
        None => String::new(),
    };
    let Header {
        name,
        impl_generics,
        ty_generics,
        where_clause,
        ..
    } = h;
    let (e, _) = entity;
    let (t, _) = ts;
    let (kn, kt) = kind;
    let code = format!(
        "impl {impl_generics} {P}::Event for {name} {ty_generics} {where_clause} {{
            const FIELDS: &'static [{P}::FieldDesc] = &[{descs}];
            const KINDS: &'static [&'static str] = <{kt} as {P}::Category>::VARIANTS;
            const OBS_DIM: usize = {obs_dim};
            fn entity(&self) -> u64 {{ {P}::EventEntity::entity_id(&self.{e}) }}
            fn ts_ms(&self) -> i64 {{ ::core::convert::Into::<i64>::into(self.{t}) }}
            fn kind(&self) -> u16 {{ {P}::Category::index(self.{kn}) }}
            fn encode(&self, slot: &mut [f32]) {{ {encode} }}
            fn text(&self) -> ::core::option::Option<(f32, &[i8])> {{ {text_fn} }}
            {group_fn}
            {global_fn}
        }}"
    );
    code.parse().map_err(|e| format!("generated code: {e:?}"))
}

/// `#[derive(Category)]` on a unit-only enum: its variant names, positions, and one-hot slot
/// encoding (so a field of this type needs no attribute).
#[proc_macro_derive(Category)]
pub fn derive_category(input: TokenStream) -> TokenStream {
    match category(input) {
        Ok(ts) => ts,
        Err(e) => error(&format!("watt::Category: {e}")),
    }
}

fn category(input: TokenStream) -> Result<TokenStream, String> {
    let h = header(input, "enum")?;
    if h.generic {
        return Err("generic enums are not supported".into());
    }
    let mut variants = Vec::new();
    for v in split_commas(&h.body) {
        let mut i = 0usize;
        attrs(&v, &mut i);
        let Some(TokenTree::Ident(id)) = v.get(i) else {
            return Err("expected a variant name".into());
        };
        if v.get(i + 1).is_some_and(|t| !is_punct(t, '=')) {
            return Err(format!("variant `{id}` must be a unit variant"));
        }
        variants.push(id.to_string());
    }
    if variants.is_empty() || variants.len() > usize::from(u16::MAX) {
        return Err("needs 1..=65535 variants".into());
    }
    let name = h.name;
    let names: Vec<String> = variants.iter().map(|v| format!("{v:?}")).collect();
    let arms: String = variants
        .iter()
        .enumerate()
        .map(|(k, v)| format!("Self::{v} => {k}u16,"))
        .collect();
    let back: String = variants
        .iter()
        .enumerate()
        .map(|(k, v)| format!("{k}u16 => ::core::option::Option::Some(Self::{v}),"))
        .collect();
    let n = variants.len();
    let code = format!(
        "impl {P}::Category for {name} {{
            const VARIANTS: &'static [&'static str] = &[{names}];
            fn index(self) -> u16 {{ match self {{ {arms} }} }}
            fn from_index(i: u16) -> ::core::option::Option<Self> {{
                match i {{ {back} _ => ::core::option::Option::None }}
            }}
        }}
        impl {P}::EventField for {name} {{
            const TYPE: {P}::FieldType = {P}::FieldType::Category;
            const WIDTH: usize = {n};
            fn variants() -> &'static [&'static str] {{ <Self as {P}::Category>::VARIANTS }}
            fn write(&self, out: &mut [f32]) {{ {P}::write_category(*self, out) }}
        }}",
        names = names.join(", ")
    );
    code.parse().map_err(|e| format!("generated code: {e:?}"))
}
