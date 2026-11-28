//! String operators on the CPU: StringConcat, StringSplit, StringNormalizer,
//! RegexFullMatch, and ai.onnx.ml LabelEncoder. Regular expressions use a small
//! backtracking matcher for the RE2 subset described at `Regex`.
use crate::{
    Error, Result,
    extended::{check_attributes, required},
    ir::attr,
    onnx::Node,
    tensor::{Data, Tensor, broadcast, broadcast_strides, offset},
};

#[derive(Debug, Clone)]
pub enum Strings {
    Concat,
    Split {
        delimiter: Option<String>,
        max_split: Option<usize>,
    },
    Normalize {
        case: Case,
        case_sensitive: bool,
        stopwords: Vec<String>,
    },
    FullMatch(Regex),
    LabelEncoder {
        keys: Tensor,
        values: Tensor,
        default: Tensor,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum Case {
    Keep,
    Lower,
    Upper,
}

fn text(bytes: &[u8]) -> Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| Error::Invalid("attribute is not UTF-8".into()))
}

pub(crate) fn lower(n: &Node) -> Result<Option<Strings>> {
    let string = |name: &str| -> Result<Option<String>> {
        attr(n, name, 3)?.map(|a| text(&a.s)).transpose()
    };
    Ok(Some(match n.op.as_str() {
        "StringConcat" => {
            check_attributes(n, &[])?;
            Strings::Concat
        }
        "StringSplit" => {
            check_attributes(n, &["delimiter", "maxsplit"])?;
            Strings::Split {
                delimiter: string("delimiter")?.filter(|d| !d.is_empty()),
                max_split: attr(n, "maxsplit", 2)?
                    .map(|a| usize::try_from(a.i).map_err(|_| Error::Invalid("maxsplit".into())))
                    .transpose()?,
            }
        }
        "StringNormalizer" => {
            check_attributes(
                n,
                &[
                    "case_change_action",
                    "is_case_sensitive",
                    "locale",
                    "stopwords",
                ],
            )?;
            Strings::Normalize {
                case: match string("case_change_action")?.as_deref().unwrap_or("NONE") {
                    "NONE" => Case::Keep,
                    "LOWER" => Case::Lower,
                    "UPPER" => Case::Upper,
                    other => return Err(Error::Invalid(format!("case_change_action {other}"))),
                },
                case_sensitive: attr(n, "is_case_sensitive", 2)?.is_some_and(|a| a.i != 0),
                stopwords: attr(n, "stopwords", 8)?
                    .map_or(Ok(vec![]), |a| a.strings.iter().map(|s| text(s)).collect())?,
            }
        }
        "RegexFullMatch" => {
            check_attributes(n, &["pattern"])?;
            let pattern = string("pattern")?
                .ok_or_else(|| Error::Invalid("RegexFullMatch needs a pattern".into()))?;
            Strings::FullMatch(Regex::parse(&pattern)?)
        }
        _ => return Ok(None),
    }))
}

/// LabelEncoder from the ai.onnx.ml domain.
pub(crate) fn lower_ml(n: &Node) -> Result<Option<Strings>> {
    if n.op != "LabelEncoder" {
        return Ok(None);
    }
    let names = ["strings", "int64s", "floats"];
    let mut known = vec!["keys_tensor", "values_tensor", "default_tensor"];
    let lists: Vec<String> = names
        .iter()
        .flat_map(|k| [format!("keys_{k}"), format!("values_{k}")])
        .collect();
    let defaults = ["default_string", "default_int64", "default_float"];
    known.extend(lists.iter().map(String::as_str));
    known.extend(defaults);
    check_attributes(n, &known)?;
    // Keys and values come from a list attribute or a tensor attribute.
    let list = |side: &str| -> Result<Option<Tensor>> {
        if let Some(t) = attr(n, &format!("{side}_tensor"), 4)?.and_then(|a| a.tensor.as_ref()) {
            return Tensor::decode(t).map(Some);
        }
        if let Some(a) = attr(n, &format!("{side}_strings"), 8)? {
            let v = a
                .strings
                .iter()
                .map(|s| text(s))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Some(Tensor {
                shape: vec![v.len()],
                data: Data::Strings(v),
            }));
        }
        if let Some(a) = attr(n, &format!("{side}_int64s"), 7)? {
            return Ok(Some(Tensor {
                shape: vec![a.ints.len()],
                data: Data::I64(a.ints.clone()),
            }));
        }
        if let Some(a) = attr(n, &format!("{side}_floats"), 6)? {
            return Ok(Some(Tensor {
                shape: vec![a.floats.len()],
                data: Data::F32(a.floats.clone()),
            }));
        }
        Ok(None)
    };
    let keys = list("keys")?.ok_or_else(|| Error::Invalid("LabelEncoder keys".into()))?;
    let values = list("values")?.ok_or_else(|| Error::Invalid("LabelEncoder values".into()))?;
    if keys.shape != values.shape || keys.shape.len() != 1 {
        return Err(Error::Invalid("LabelEncoder keys and values differ".into()));
    }
    let scalar = |data| Tensor {
        shape: vec![1],
        data,
    };
    let default = match attr(n, "default_tensor", 4)?.and_then(|a| a.tensor.as_ref()) {
        Some(t) => Tensor::decode(t)?,
        None => match &values.data {
            Data::Strings(_) => scalar(Data::Strings(vec![
                attr(n, "default_string", 3)?.map_or(Ok("_Unused".to_owned()), |a| text(&a.s))?,
            ])),
            Data::I64(_) => scalar(Data::I64(vec![
                attr(n, "default_int64", 2)?.map_or(-1, |a| a.i),
            ])),
            Data::F32(_) => scalar(Data::F32(vec![
                attr(n, "default_float", 1)?.map_or(-0., |a| a.f),
            ])),
            _ => return Err(Error::Unsupported("LabelEncoder value type".into())),
        },
    };
    if default.data.dtype() != values.data.dtype() {
        return Err(Error::Invalid("LabelEncoder default type".into()));
    }
    Ok(Some(Strings::LabelEncoder {
        keys,
        values,
        default,
    }))
}

fn strings(t: &Tensor) -> Result<&[String]> {
    match &t.data {
        Data::Strings(v) => Ok(v),
        _ => Err(Error::Invalid("expected a string tensor".into())),
    }
}

/// Python's str.split: on runs of whitespace without a delimiter, else on each delimiter.
fn split(s: &str, delimiter: Option<&str>, max_split: Option<usize>) -> Vec<String> {
    let limit = max_split.map_or(usize::MAX, |m| m.saturating_add(1));
    match delimiter {
        Some(d) => s.splitn(limit, d).map(str::to_owned).collect(),
        None => {
            let mut parts = Vec::new();
            let mut rest = s.trim_start();
            while !rest.is_empty() {
                if parts.len() + 1 == limit {
                    parts.push(rest.trim_end().to_owned());
                    break;
                }
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                parts.push(rest[..end].to_owned());
                rest = rest[end..].trim_start();
            }
            parts
        }
    }
}

impl Strings {
    pub(crate) fn arity(&self) -> ((usize, usize), (usize, usize)) {
        match self {
            Self::Concat => ((2, 2), (1, 1)),
            Self::Split { .. } => ((1, 1), (1, 2)),
            _ => ((1, 1), (1, 1)),
        }
    }

    pub(crate) fn evaluate(&self, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
        let x = required(args, 0, "string operator")?;
        Ok(match self {
            Self::Concat => {
                let y = required(args, 1, "StringConcat")?;
                let (a, b) = (strings(x)?, strings(y)?);
                let shape = broadcast(&x.shape, &y.shape)?;
                let (sa, sb) = (
                    broadcast_strides(&x.shape, &shape)?,
                    broadcast_strides(&y.shape, &shape)?,
                );
                let n = shape.iter().product();
                let v = (0..n)
                    .map(|i| format!("{}{}", a[offset(i, &shape, &sa)], b[offset(i, &shape, &sb)]))
                    .collect();
                vec![Tensor {
                    shape,
                    data: Data::Strings(v),
                }]
            }
            Self::Split {
                delimiter,
                max_split,
            } => {
                let parts: Vec<Vec<String>> = strings(x)?
                    .iter()
                    .map(|s| split(s, delimiter.as_deref(), *max_split))
                    .collect();
                let width = parts.iter().map(Vec::len).max().unwrap_or(0);
                let mut shape = x.shape.clone();
                shape.push(width);
                let counts = parts.iter().map(|p| p.len() as i64).collect();
                let padded = parts
                    .into_iter()
                    .flat_map(|mut p| {
                        p.resize(width, String::new());
                        p
                    })
                    .collect();
                vec![
                    Tensor {
                        shape,
                        data: Data::Strings(padded),
                    },
                    Tensor {
                        shape: x.shape.clone(),
                        data: Data::I64(counts),
                    },
                ]
            }
            Self::Normalize {
                case,
                case_sensitive,
                stopwords,
            } => {
                let rows = match x.shape.as_slice() {
                    [_] => None,
                    [1, _] => Some(1),
                    _ => return Err(Error::Invalid("StringNormalizer input shape".into())),
                };
                let fold = |s: &str| {
                    if *case_sensitive {
                        s.to_owned()
                    } else {
                        s.to_lowercase()
                    }
                };
                let stop: Vec<String> = stopwords.iter().map(|s| fold(s)).collect();
                let mut kept: Vec<String> = strings(x)?
                    .iter()
                    .filter(|s| !stop.contains(&fold(s)))
                    .map(|s| match case {
                        Case::Keep => s.clone(),
                        Case::Lower => s.to_lowercase(),
                        Case::Upper => s.to_uppercase(),
                    })
                    .collect();
                // With every element removed, the output holds one empty string.
                if kept.is_empty() {
                    kept.push(String::new());
                }
                let shape = match rows {
                    Some(r) => vec![r, kept.len()],
                    None => vec![kept.len()],
                };
                vec![Tensor {
                    shape,
                    data: Data::Strings(kept),
                }]
            }
            Self::FullMatch(re) => vec![Tensor {
                shape: x.shape.clone(),
                data: Data::Bool(strings(x)?.iter().map(|s| re.full_match(s)).collect()),
            }],
            Self::LabelEncoder {
                keys,
                values,
                default,
            } => {
                let index = |i: usize| keys.data.select(std::iter::once(i));
                let n = keys.shape[0];
                let entries: Vec<Data> = (0..n).map(index).collect();
                let picks = (0..x.shape.iter().product::<usize>())
                    .map(|i| {
                        let item = x.data.select(std::iter::once(i));
                        entries.iter().position(|k| *k == item)
                    })
                    .collect::<Vec<_>>();
                let mut data = default.data.select(std::iter::empty());
                for p in picks {
                    match p {
                        Some(j) => data.extend_slice(&values.data, j..j + 1)?,
                        None => data.extend_slice(&default.data, 0..1)?,
                    }
                }
                vec![Tensor {
                    shape: x.shape.clone(),
                    data,
                }]
            }
        })
    }
}

/// A regular expression in the subset of RE2 syntax that the ONNX tests use: literals,
/// `.`, classes with ranges, `\w \W \d \D \s \S`, escapes, `^ $ \b \B`, groups,
/// alternation and the quantifiers `* + ? {m} {m,} {m,n}` (greedy). Classes are ASCII.
#[derive(Debug, Clone)]
pub struct Regex(Pattern);

#[derive(Debug, Clone)]
enum Pattern {
    Alternatives(Vec<Pattern>),
    Sequence(Vec<(Pattern, usize, usize)>),
    Char(char),
    Any,
    Class(Vec<(char, char)>, bool),
    Start,
    End,
    Boundary(bool),
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
}

fn class_escape(c: char) -> Option<(Vec<(char, char)>, bool)> {
    let word = vec![('0', '9'), ('A', 'Z'), ('a', 'z'), ('_', '_')];
    let space = vec![(' ', ' '), ('\t', '\r')];
    Some(match c {
        'w' => (word, false),
        'W' => (word, true),
        'd' => (vec![('0', '9')], false),
        'D' => (vec![('0', '9')], true),
        's' => (space, false),
        'S' => (space, true),
        _ => return None,
    })
}

fn literal_escape(c: char) -> char {
    match c {
        'n' => '\n',
        't' => '\t',
        'r' => '\r',
        c => c,
    }
}

impl Parser<'_> {
    fn error() -> Error {
        Error::Unsupported("regular expression syntax".into())
    }

    fn alternatives(&mut self) -> Result<Pattern> {
        let mut options = vec![self.sequence()?];
        while self.chars.peek() == Some(&'|') {
            self.chars.next();
            options.push(self.sequence()?);
        }
        Ok(Pattern::Alternatives(options))
    }

    fn sequence(&mut self) -> Result<Pattern> {
        let mut items = Vec::new();
        while let Some(&c) = self.chars.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            let (low, high) = self.quantifier()?;
            items.push((atom, low, high));
        }
        Ok(Pattern::Sequence(items))
    }

    fn number(&mut self) -> Option<usize> {
        let mut digits = String::new();
        while let Some(&c) = self.chars.peek().filter(|c| c.is_ascii_digit()) {
            digits.push(c);
            self.chars.next();
        }
        digits.parse().ok()
    }

    fn quantifier(&mut self) -> Result<(usize, usize)> {
        let q = match self.chars.peek() {
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('?') => (0, 1),
            Some('{') => {
                self.chars.next();
                let low = self.number().ok_or_else(Self::error)?;
                let high = if self.chars.peek() == Some(&',') {
                    self.chars.next();
                    self.number().unwrap_or(usize::MAX)
                } else {
                    low
                };
                if self.chars.next() != Some('}') {
                    return Err(Self::error());
                }
                return Ok((low, high));
            }
            _ => return Ok((1, 1)),
        };
        self.chars.next();
        if self.chars.peek() == Some(&'?') {
            return Err(Error::Unsupported(
                "lazy regular expression quantifier".into(),
            ));
        }
        Ok(q)
    }

    fn atom(&mut self) -> Result<Pattern> {
        Ok(match self.chars.next().ok_or_else(Self::error)? {
            '(' => {
                if self.chars.peek() == Some(&'?') {
                    return Err(Error::Unsupported("regular expression group flags".into()));
                }
                let inner = self.alternatives()?;
                if self.chars.next() != Some(')') {
                    return Err(Self::error());
                }
                inner
            }
            '.' => Pattern::Any,
            '^' => Pattern::Start,
            '$' => Pattern::End,
            '[' => self.class()?,
            '\\' => match self.chars.next().ok_or_else(Self::error)? {
                'b' => Pattern::Boundary(true),
                'B' => Pattern::Boundary(false),
                c => match class_escape(c) {
                    Some((ranges, negated)) => Pattern::Class(ranges, negated),
                    None if c.is_ascii_alphanumeric() && !"ntr".contains(c) => {
                        return Err(Error::Unsupported(format!(
                            "regular expression escape \\{c}"
                        )));
                    }
                    None => Pattern::Char(literal_escape(c)),
                },
            },
            c @ ('*' | '+' | '?' | '{' | ')') => {
                return Err(Error::Invalid(format!(
                    "misplaced {c} in regular expression"
                )));
            }
            c => Pattern::Char(c),
        })
    }

    fn class(&mut self) -> Result<Pattern> {
        let negated = self.chars.peek() == Some(&'^');
        if negated {
            self.chars.next();
        }
        let mut ranges = Vec::new();
        let mut first = true;
        loop {
            let c = self.chars.next().ok_or_else(Self::error)?;
            if c == ']' && !first {
                break;
            }
            first = false;
            let low = if c == '\\' {
                let e = self.chars.next().ok_or_else(Self::error)?;
                if let Some((more, false)) = class_escape(e) {
                    ranges.extend(more);
                    continue;
                }
                if class_escape(e).is_some() {
                    return Err(Error::Unsupported("negated escape inside a class".into()));
                }
                literal_escape(e)
            } else {
                c
            };
            let mut ahead = self.chars.clone();
            if ahead.next() == Some('-') && ahead.peek().is_some_and(|&n| n != ']') {
                self.chars.next();
                let high = self.chars.next().ok_or_else(Self::error)?;
                ranges.push((low, high));
            } else {
                ranges.push((low, low));
            }
        }
        Ok(Pattern::Class(ranges, negated))
    }
}

fn is_word(c: Option<&char>) -> bool {
    c.is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
}

impl Regex {
    pub fn parse(pattern: &str) -> Result<Self> {
        let mut p = Parser {
            chars: pattern.chars().peekable(),
        };
        let node = p.alternatives()?;
        if p.chars.next().is_some() {
            return Err(Parser::error());
        }
        Ok(Self(node))
    }

    pub fn full_match(&self, s: &str) -> bool {
        let text: Vec<char> = s.chars().collect();
        Self::matches(&self.0, &text, 0, &mut |end| end == text.len())
    }

    /// Match `node` at `at`, calling `next` with each possible end until one succeeds.
    fn matches(
        node: &Pattern,
        text: &[char],
        at: usize,
        next: &mut dyn FnMut(usize) -> bool,
    ) -> bool {
        let one = |ok: bool| ok && at < text.len();
        match node {
            Pattern::Alternatives(options) => {
                options.iter().any(|o| Self::matches(o, text, at, next))
            }
            Pattern::Sequence(items) => Self::sequence(items, text, at, next),
            Pattern::Char(c) => one(text.get(at) == Some(c)) && next(at + 1),
            Pattern::Any => one(text.get(at).is_some_and(|&c| c != '\n')) && next(at + 1),
            Pattern::Class(ranges, negated) => {
                one(text.get(at).is_some_and(|&c| {
                    ranges.iter().any(|&(lo, hi)| lo <= c && c <= hi) != *negated
                })) && next(at + 1)
            }
            Pattern::Start => at == 0 && next(at),
            Pattern::End => at == text.len() && next(at),
            Pattern::Boundary(want) => {
                let before = is_word(at.checked_sub(1).and_then(|i| text.get(i)));
                (before != is_word(text.get(at))) == *want && next(at)
            }
        }
    }

    fn sequence(
        items: &[(Pattern, usize, usize)],
        text: &[char],
        at: usize,
        next: &mut dyn FnMut(usize) -> bool,
    ) -> bool {
        let Some(((node, low, high), rest)) = items.split_first() else {
            return next(at);
        };
        Self::repeat(node, *low, *high, rest, text, at, next)
    }

    /// Greedy repetition between `low` and `high` times, then the rest of the sequence.
    fn repeat(
        node: &Pattern,
        low: usize,
        high: usize,
        rest: &[(Pattern, usize, usize)],
        text: &[char],
        at: usize,
        next: &mut dyn FnMut(usize) -> bool,
    ) -> bool {
        if high > 0
            && Self::matches(node, text, at, &mut |end| {
                // Past the minimum count, an empty match makes no progress; stop there.
                (end != at || low > 0)
                    && Self::repeat(node, low.saturating_sub(1), high - 1, rest, text, end, next)
            })
        {
            return true;
        }
        low == 0 && Self::sequence(rest, text, at, next)
    }
}

#[test]
fn regular_expressions_follow_re2() {
    let re = Regex::parse(r"(\W|^)[\w.\-]{0,25}@(yahoo|gmail)\.com(\W|$)").unwrap();
    assert!(re.full_match("account@gmail.com"));
    assert!(!re.full_match("account@hotmail.com"));
    let re = Regex::parse(r"www\.[\w.-]+\.\bcom\b").unwrap();
    assert!(re.full_match("www.google.com"));
    assert!(!re.full_match("www.facebook.org"));
    assert!(Regex::parse("a{2,3}b?").unwrap().full_match("aaa"));
    assert!(!Regex::parse("a{2,3}").unwrap().full_match("aaaa"));
}

#[test]
fn zero_width_assertions_match_once() {
    assert!(Regex::parse(r"x\b").unwrap().full_match("x"));
    assert!(Regex::parse(r"(a|b)c").unwrap().full_match("bc"));
    assert!(!Regex::parse(r"x\B").unwrap().full_match("x"));
}
