//! Deterministic HTML article-block features and the compact CSR inference format.
//!
//! This module deliberately does not generate or rewrite article text.  It only
//! parses existing DOM text blocks, computes numeric features, and selects the
//! blocks whose scores cross a fixed threshold.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub const FEATURE_DIM: usize = 128;
pub const BLOCK: usize = 32;
pub const CSR_MAGIC: &[u8; 8] = b"BQCSR001";
const DATASET_MAGIC: &[u8; 8] = b"HXDS0001";

pub const FEATURE_NAMES: [&str; FEATURE_DIM] = [
    "tag_p",
    "tag_h1",
    "tag_h2",
    "tag_h3",
    "tag_h4",
    "tag_h5",
    "tag_h6",
    "tag_article",
    "tag_section",
    "tag_div",
    "tag_li",
    "tag_blockquote",
    "tag_nav",
    "tag_footer",
    "tag_aside",
    "tag_header",
    "tag_main",
    "tag_other",
    "log_char_len",
    "log_word_len",
    "link_density",
    "punct_density_x4",
    "dom_depth_div16",
    "document_position",
    "uppercase_density_x2",
    "digit_density_x2",
    "mean_word_len_div16",
    "ends_sentence",
    "has_boiler_hint",
    "has_content_hint",
    "ancestor_article",
    "ancestor_main",
    "ancestor_boiler_tag",
    "is_heading",
    "is_list_item",
    "is_semantic_container",
    "prose_length_interaction",
    "punct_length_interaction",
    "chars_ge_48",
    "chars_ge_96",
    "chars_ge_192",
    "words_ge_12",
    "words_ge_24",
    "words_ge_48",
    "has_class_or_id",
    "parent_p",
    "parent_li",
    "parent_article_or_main",
    "parent_boiler_tag",
    "direct_text_fraction",
    "link_free_log_chars",
    "hash_boiler_0",
    "hash_boiler_1",
    "hash_boiler_2",
    "hash_boiler_3",
    "hash_content_0",
    "hash_content_1",
    "hash_content_2",
    "hash_content_3",
    "bias",
    "short_link",
    "long_unlinked_prose",
    "terminal_colon",
    "many_links",
    "stopword_ratio",
    "stopword_count_log",
    "starts_capital",
    "words_ge_8",
    "sentence_count_log",
    "avg_sentence_len_div64",
    "punct_period_x4",
    "punct_comma_x4",
    "punct_semicolon_x8",
    "punct_colon_x8",
    "punct_question_x8",
    "punct_exclaim_x8",
    "nav_separator_density",
    "unique_word_ratio",
    "repeated_word_ratio",
    "number_count_log",
    "contains_year",
    "contains_currency",
    "contains_email_or_phone",
    "has_colon_list",
    "has_bullet_chars",
    "non_ascii_ratio",
    "whitespace_ratio",
    "quote_density",
    "paren_density",
    "child_count_log",
    "ancestor_nav",
    "ancestor_header",
    "ancestor_footer",
    "ancestor_aside",
    "ancestor_form",
    "ancestor_table",
    "parent_div",
    "parent_section",
    "parent_nav",
    "parent_footer",
    "parent_header",
    "prev_text_len_delta",
    "next_text_len_delta",
    "prev_link_density_delta",
    "next_link_density_delta",
    "same_tag_prev",
    "same_tag_next",
    "same_depth_prev",
    "same_depth_next",
    "len_vs_page_max",
    "len_vs_page_median",
    "sibling_index_norm",
    "is_first_block",
    "is_last_block",
    "link_count_log",
    "avg_link_text_len_div64",
    "text_to_tag_ratio",
    "hash_boiler_4",
    "hash_boiler_5",
    "hash_boiler_6",
    "hash_boiler_7",
    "hash_content_4",
    "hash_content_5",
    "hash_content_6",
    "hash_content_7",
    "byline_or_date_hint",
    "caption_or_credit_hint",
    "p_long_low_link",
];

const TAGS: [&str; 17] = [
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "article",
    "section",
    "div",
    "li",
    "blockquote",
    "nav",
    "footer",
    "aside",
    "header",
    "main",
];
const BOILER_TOKENS: &[&str] = &[
    "nav",
    "menu",
    "footer",
    "sidebar",
    "cookie",
    "advert",
    "ads",
    "related",
    "share",
    "social",
    "comment",
    "subscribe",
    "promo",
    "banner",
    "breadcrumb",
    "sponsor",
    "newsletter",
    "widget",
    "modal",
    "popup",
    "consent",
    "gdpr",
    "toolbar",
    "pagination",
];
const STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on", "for", "with",
    "as", "at", "by", "from", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "this", "that", "these", "those", "he", "she", "they", "we", "you", "i", "his", "her", "their",
    "our", "your", "my", "not", "no", "so", "than", "too", "very", "can", "could", "should",
    "would", "may", "might", "will", "just", "about", "into", "over", "after", "before", "between",
    "also", "more", "most", "some", "such", "only", "own", "same", "up", "out", "down", "off",
    "again", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "few", "other",
];
const CONTENT_TOKENS: &[&str] = &[
    "article",
    "content",
    "main",
    "post",
    "entry",
    "story",
    "body",
    "headline",
    "article-body",
    "post-content",
    "entry-content",
    "story-body",
    "prose",
    "richtext",
    "markdown",
    "documentation",
];

#[derive(Clone, Debug)]
pub struct TextBlock {
    pub tag: String,
    pub text: String,
    pub label: Option<u8>,
    pub features: [f32; FEATURE_DIM],
}

#[derive(Clone, Debug)]
pub struct Document {
    pub name: String,
    pub blocks: Vec<TextBlock>,
}

/// Cut a document into overlapping `window`-block windows with `stride`,
/// aligning the last window to the end so every block is covered.
pub fn make_windows(
    doc: &Document,
    window: usize,
    stride: usize,
) -> Result<Vec<(usize, usize, Document)>, String> {
    if window == 0 || stride == 0 || stride >= window {
        return Err("windows need 0 < stride < window".into());
    }
    let n = doc.blocks.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let spans: Vec<(usize, usize)> = if n <= window {
        vec![(0, n)]
    } else {
        let mut spans = Vec::new();
        let mut start = 0usize;
        while start + window < n {
            spans.push((start, start + window));
            start += stride;
        }
        let tail = n - window;
        if spans.last().map(|&(_, end)| end) != Some(n) {
            spans.push((tail, n));
        }
        spans
    };
    Ok(spans
        .into_iter()
        .map(|(start, end)| {
            (
                start,
                end,
                Document {
                    name: format!("{}|{start}|{end}", doc.name),
                    blocks: doc.blocks[start..end].to_vec(),
                },
            )
        })
        .collect())
}

/// Average overlapping window logits back into one score per block.
pub fn aggregate_window_logits(
    windows: &[(usize, usize, Document)],
    logits: &[Vec<f32>],
    total_blocks: usize,
) -> Result<Vec<f32>, String> {
    if windows.len() != logits.len() {
        return Err("window/logit count mismatch".into());
    }
    let mut sum = vec![0.0f32; total_blocks];
    let mut count = vec![0u32; total_blocks];
    for ((start, end, doc), scores) in windows.iter().zip(logits) {
        if end - start != doc.blocks.len() || scores.len() != doc.blocks.len() {
            return Err("window shape mismatch".into());
        }
        for (j, &z) in scores.iter().enumerate() {
            sum[start + j] += z;
            count[start + j] += 1;
        }
    }
    if count.contains(&0) {
        return Err("a block was not covered by any window".into());
    }
    Ok(sum
        .into_iter()
        .zip(count)
        .map(|(s, c)| s / c as f32)
        .collect())
}

impl Document {
    pub fn labels(&self) -> Option<Vec<u8>> {
        self.blocks.iter().map(|b| b.label).collect()
    }

    pub fn features(&self) -> Vec<f32> {
        self.blocks.iter().flat_map(|b| b.features).collect()
    }
}

#[derive(Clone, Debug)]
pub struct Dataset {
    pub docs: Vec<Document>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetStats {
    pub documents: usize,
    pub nodes: usize,
    pub positive: usize,
    pub negative: usize,
    pub positive_fraction: f64,
    pub min_nodes: usize,
    pub max_nodes: usize,
    pub mean_nodes: f64,
}

impl Dataset {
    pub fn stats(&self) -> DatasetStats {
        let nodes = self.docs.iter().map(|d| d.blocks.len()).sum::<usize>();
        let positive = self
            .docs
            .iter()
            .flat_map(|d| &d.blocks)
            .filter(|b| b.label == Some(1))
            .count();
        let min_nodes = self.docs.iter().map(|d| d.blocks.len()).min().unwrap_or(0);
        let max_nodes = self.docs.iter().map(|d| d.blocks.len()).max().unwrap_or(0);
        DatasetStats {
            documents: self.docs.len(),
            nodes,
            positive,
            negative: nodes - positive,
            positive_fraction: positive as f64 / nodes.max(1) as f64,
            min_nodes,
            max_nodes,
            mean_nodes: nodes as f64 / self.docs.len().max(1) as f64,
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::new();
        out.extend_from_slice(DATASET_MAGIC);
        push_u32(&mut out, FEATURE_DIM as u32);
        push_u32(&mut out, self.docs.len() as u32);
        for doc in &self.docs {
            let name = doc.name.as_bytes();
            push_u32(&mut out, name.len() as u32);
            out.extend_from_slice(name);
            push_u32(&mut out, doc.blocks.len() as u32);
            for block in &doc.blocks {
                push_u32(&mut out, block.label.unwrap_or(255) as u32);
                push_u32(&mut out, block.tag.len() as u32);
                out.extend_from_slice(block.tag.as_bytes());
                push_u32(&mut out, block.text.len() as u32);
                out.extend_from_slice(block.text.as_bytes());
                for &v in &block.features {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        std::fs::write(path, out).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut r = ByteReader::new(&data);
        if r.take(8)? != DATASET_MAGIC.as_slice() {
            return Err("bad HTML dataset magic".into());
        }
        if r.u32()? as usize != FEATURE_DIM {
            return Err("HTML dataset feature dimension mismatch".into());
        }
        let ndocs = r.u32()? as usize;
        let mut docs = Vec::with_capacity(ndocs);
        for di in 0..ndocs {
            let name = r.string()?;
            let nblocks = r.u32()? as usize;
            if nblocks == 0 || nblocks > 1_000_000 {
                return Err(format!("invalid block count in document {di}"));
            }
            let mut blocks = Vec::with_capacity(nblocks);
            for _ in 0..nblocks {
                let raw_label = r.u32()?;
                let label = match raw_label {
                    0 | 1 => Some(raw_label as u8),
                    255 => None,
                    _ => return Err("invalid HTML node label".into()),
                };
                let tag = r.string()?;
                let text = r.string()?;
                let mut features = [0.0; FEATURE_DIM];
                for v in &mut features {
                    *v = r.f32()?;
                    if !v.is_finite() {
                        return Err("non-finite HTML dataset feature".into());
                    }
                }
                blocks.push(TextBlock {
                    tag,
                    text,
                    label,
                    features,
                });
            }
            docs.push(Document { name, blocks });
        }
        if !r.is_empty() {
            return Err("trailing bytes in HTML dataset".into());
        }
        Ok(Self { docs })
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or("dataset offset overflow")?;
        if end > self.data.len() {
            return Err("truncated HTML dataset".into());
        }
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec())
            .map_err(|_| "invalid UTF-8 in HTML dataset".into())
    }

    fn is_empty(&self) -> bool {
        self.at == self.data.len()
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[derive(Debug)]
enum Part {
    Text(String),
    Child(usize),
}

#[derive(Debug)]
struct RawNode {
    tag: String,
    class_id: String,
    label: Option<u8>,
    parts: Vec<Part>,
    children: Vec<usize>,
    depth: usize,
    parent: Option<usize>,
    content_start: usize,
    content_len: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ParseProfile {
    /// Tag scanning, text aggregation and block selection.
    pub parse_ms: f64,
    /// 128-feature computation.
    pub feature_ms: f64,
}

/// Extract text-bearing leaf DOM blocks. Containers with selected descendants
/// are omitted, preventing duplicate `<article>` and `<p>` copies of one text.
pub fn parse_document(html: &str, name: impl Into<String>) -> Result<Document, String> {
    parse_document_profiled(html, name).map(|(doc, _)| doc)
}

/// Same parser, also returning a stage breakdown for benchmarking.
pub fn parse_document_profiled(
    html: &str,
    name: impl Into<String>,
) -> Result<(Document, ParseProfile), String> {
    let t_start = Instant::now();
    let mut nodes = vec![RawNode {
        tag: "#root".into(),
        class_id: String::new(),
        label: None,
        parts: Vec::new(),
        children: Vec::new(),
        depth: 0,
        parent: None,
        content_start: 0,
        content_len: html.len(),
    }];
    let mut stack = vec![0usize];
    let mut at = 0usize;
    while at < html.len() {
        let Some(rel) = html[at..].find('<') else {
            let parent = *stack.last().unwrap();
            nodes[parent].parts.push(Part::Text(html[at..].to_string()));
            break;
        };
        let lt = at + rel;
        let parent = *stack.last().unwrap();
        nodes[parent]
            .parts
            .push(Part::Text(html[at..lt].to_string()));
        if html[lt..].starts_with("<!--") {
            let end = html[lt + 4..]
                .find("-->")
                .map(|v| lt + 4 + v + 3)
                .unwrap_or(html.len());
            at = end;
            continue;
        }
        let Some(gt) = find_tag_end(html, lt + 1) else {
            break;
        };
        let inside = &html[lt + 1..gt];
        at = gt + 1;
        if inside.starts_with('!') || inside.starts_with('?') {
            continue;
        }
        if let Some(rest) = inside.strip_prefix('/') {
            let tag = rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if let Some(pos) = stack.iter().rposition(|&i| nodes[i].tag == tag) {
                nodes[pos].content_len = lt.saturating_sub(nodes[pos].content_start);
                stack.truncate(pos);
            }
            continue;
        }
        let (tag, attrs) = parse_start_tag(inside);
        if tag.is_empty() {
            continue;
        }
        if tag == "script" || tag == "style" || tag == "noscript" || tag == "template" {
            let close = format!("</{tag}");
            if let Some(end) = find_ascii_case_insensitive(&html[at..], &close) {
                let close_start = at + end;
                at = find_tag_end(html, close_start + 2)
                    .map(|v| v + 1)
                    .unwrap_or(html.len());
            } else {
                at = html.len();
            }
            continue;
        }
        let parent = *stack.last().unwrap();
        let id = nodes.len();
        nodes.push(RawNode {
            tag: tag.clone(),
            class_id: attrs.class_id,
            label: attrs.label,
            parts: Vec::new(),
            children: Vec::new(),
            depth: nodes[parent].depth + 1,
            parent: Some(parent),
            content_start: at,
            content_len: html.len().saturating_sub(at),
        });
        nodes[parent].children.push(id);
        nodes[parent].parts.push(Part::Child(id));
        if !is_void_tag(&tag) && !inside.trim_end().ends_with('/') {
            stack.push(id);
        }
    }

    let parse_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let t_feat = Instant::now();
    // Aggregate text per selected block only: selected blocks are disjoint, so
    // this is linear in the page size instead of re-concatenating every ancestor.
    let mut text_len = vec![0usize; nodes.len()];
    let mut has_text = vec![false; nodes.len()];
    let mut link_chars = vec![0usize; nodes.len()];
    let mut link_count = vec![0usize; nodes.len()];
    aggregate_stats(
        0,
        &nodes,
        &mut text_len,
        &mut has_text,
        &mut link_chars,
        &mut link_count,
    );
    let mut block_idx: Vec<(usize, Option<u8>)> = Vec::new();
    collect_block_indices(0, None, &nodes, &has_text, &mut block_idx);
    let mut infos: Vec<BlockInfo> = Vec::with_capacity(block_idx.len());
    let mut labels: Vec<Option<u8>> = Vec::with_capacity(block_idx.len());
    for (idx, label) in block_idx {
        let raw = &nodes[idx];
        let (text, direct_chars) = aggregate_text(idx, &nodes);
        labels.push(label);
        infos.push(BlockInfo {
            tag: raw.tag.clone(),
            class_id: raw.class_id.clone(),
            text,
            chars: text_len[idx],
            link_chars: link_chars[idx],
            link_count: link_count[idx],
            direct_chars,
            content_len: raw.content_len,
            depth: raw.depth,
            ancestor_article: has_ancestor_tag(raw, &nodes, "article"),
            ancestor_main: has_ancestor_tag(raw, &nodes, "main"),
            ancestor_nav: has_ancestor_tag(raw, &nodes, "nav"),
            ancestor_header: has_ancestor_tag(raw, &nodes, "header"),
            ancestor_footer: has_ancestor_tag(raw, &nodes, "footer"),
            ancestor_aside: has_ancestor_tag(raw, &nodes, "aside"),
            ancestor_form: has_ancestor_tag(raw, &nodes, "form"),
            ancestor_table: has_ancestor_tag(raw, &nodes, "table"),
            ancestor_boiler: has_ancestor_any(raw, &nodes, &["nav", "footer", "aside", "header"]),
            parent_tag: raw.parent.map(|p| nodes[p].tag.clone()).unwrap_or_default(),
            child_count: raw.children.len(),
        });
    }
    let n = infos.len();
    let page_max = infos.iter().map(|b| b.chars).max().unwrap_or(0);
    let mut lens: Vec<usize> = infos.iter().map(|b| b.chars).collect();
    lens.sort_unstable();
    let page_median = lens.get(lens.len() / 2).copied().unwrap_or(0) as f32;
    let mut out_blocks = Vec::with_capacity(n);
    for (i, info) in infos.iter().enumerate() {
        let pos = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            0.0
        };
        let features = block_features(
            info,
            i.checked_sub(1).map(|p| &infos[p]),
            infos.get(i + 1),
            page_max,
            page_median,
            i,
            n,
            pos,
        );
        out_blocks.push(TextBlock {
            tag: info.tag.clone(),
            text: info.text.clone(),
            label: labels[i],
            features,
        });
    }
    Ok((
        Document {
            name: name.into(),
            blocks: out_blocks,
        },
        ParseProfile {
            parse_ms,
            feature_ms: t_feat.elapsed().as_secs_f64() * 1000.0,
        },
    ))
}

struct BlockInfo {
    tag: String,
    class_id: String,
    text: String,
    chars: usize,
    link_chars: usize,
    link_count: usize,
    direct_chars: usize,
    content_len: usize,
    depth: usize,
    ancestor_article: bool,
    ancestor_main: bool,
    ancestor_nav: bool,
    ancestor_header: bool,
    ancestor_footer: bool,
    ancestor_aside: bool,
    ancestor_form: bool,
    ancestor_table: bool,
    ancestor_boiler: bool,
    parent_tag: String,
    child_count: usize,
}

struct ParsedAttrs {
    class_id: String,
    label: Option<u8>,
}

fn parse_start_tag(inside: &str) -> (String, ParsedAttrs) {
    let bytes = inside.as_bytes();
    let mut at = 0;
    while at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    let start = at;
    while at < bytes.len()
        && !bytes[at].is_ascii_whitespace()
        && bytes[at] != b'/'
        && bytes[at] != b'>'
    {
        at += 1;
    }
    let tag = inside[start..at].to_ascii_lowercase();
    let mut attrs = ParsedAttrs {
        class_id: String::new(),
        label: None,
    };
    while at < bytes.len() {
        while at < bytes.len() && (bytes[at].is_ascii_whitespace() || bytes[at] == b'/') {
            at += 1;
        }
        let key_start = at;
        while at < bytes.len()
            && !bytes[at].is_ascii_whitespace()
            && bytes[at] != b'='
            && bytes[at] != b'/'
        {
            at += 1;
        }
        if key_start == at {
            break;
        }
        let key = inside[key_start..at].to_ascii_lowercase();
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let mut value = "";
        if at < bytes.len() && bytes[at] == b'=' {
            at += 1;
            while at < bytes.len() && bytes[at].is_ascii_whitespace() {
                at += 1;
            }
            if at < bytes.len() && (bytes[at] == b'\'' || bytes[at] == b'"') {
                let quote = bytes[at];
                at += 1;
                let value_start = at;
                while at < bytes.len() && bytes[at] != quote {
                    at += 1;
                }
                value = &inside[value_start..at];
                at = (at + 1).min(bytes.len());
            } else {
                let value_start = at;
                while at < bytes.len() && !bytes[at].is_ascii_whitespace() && bytes[at] != b'/' {
                    at += 1;
                }
                value = &inside[value_start..at];
            }
        }
        match key.as_str() {
            "class" | "id" => {
                if !attrs.class_id.is_empty() {
                    attrs.class_id.push(' ');
                }
                attrs.class_id.push_str(value);
            }
            "data-label" | "data-article-label" => {
                attrs.label = match value.trim() {
                    "1" | "true" | "content" => Some(1),
                    "0" | "false" | "boilerplate" => Some(0),
                    _ => None,
                };
            }
            _ => {}
        }
    }
    (tag, attrs)
}

fn find_tag_end(html: &str, mut at: usize) -> Option<usize> {
    let bytes = html.as_bytes();
    let mut quote = None;
    while at < bytes.len() {
        let b = bytes[at];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'\'' || b == b'"' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(at);
        }
        at += 1;
    }
    None
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    h.windows(n.len()).position(|w| w.eq_ignore_ascii_case(n))
}

fn is_void_tag(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

/// Bottom-up text length, non-empty flag and link statistics. No strings are
/// concatenated here, so the whole page costs O(nodes).
fn aggregate_stats(
    idx: usize,
    nodes: &[RawNode],
    text_len: &mut [usize],
    has_text: &mut [bool],
    link_chars: &mut [usize],
    link_count: &mut [usize],
) {
    let mut len = 0usize;
    let mut any = false;
    let mut parts_n = 0usize;
    let mut lc = 0usize;
    let mut ln = 0usize;
    for part in &nodes[idx].parts {
        match part {
            Part::Text(raw) => {
                let c = clean_text(raw).chars().count();
                if c > 0 {
                    len += c + usize::from(parts_n > 0);
                    parts_n += 1;
                    any = true;
                }
            }
            Part::Child(child) => {
                aggregate_stats(*child, nodes, text_len, has_text, link_chars, link_count);
                if has_text[*child] {
                    len += text_len[*child] + usize::from(parts_n > 0);
                    parts_n += 1;
                    any = true;
                }
                lc += link_chars[*child];
                ln += link_count[*child];
            }
        }
    }
    if nodes[idx].tag == "a" {
        lc = len;
        ln += 1;
    }
    text_len[idx] = len;
    has_text[idx] = any;
    link_chars[idx] = lc;
    link_count[idx] = ln;
}

/// Build the text of one selected block (selected blocks are disjoint).
fn aggregate_text(idx: usize, nodes: &[RawNode]) -> (String, usize) {
    let mut text = String::with_capacity(256);
    let mut direct_chars = 0usize;
    for part in &nodes[idx].parts {
        match part {
            Part::Text(raw) => {
                let cleaned = clean_text(raw);
                direct_chars += cleaned.chars().count();
                if !cleaned.is_empty() {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(&cleaned);
                }
            }
            Part::Child(child) => {
                let (child_text, _) = aggregate_text(*child, nodes);
                if !child_text.is_empty() {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(&child_text);
                }
            }
        }
    }
    (text, direct_chars)
}

fn collect_block_indices(
    idx: usize,
    inherited_label: Option<u8>,
    nodes: &[RawNode],
    has_text: &[bool],
    out: &mut Vec<(usize, Option<u8>)>,
) {
    let label = nodes[idx].label.or(inherited_label);
    let before = out.len();
    for &child in &nodes[idx].children {
        collect_block_indices(child, label, nodes, has_text, out);
    }
    if out.len() == before && is_block_tag(&nodes[idx].tag) && has_text[idx] {
        out.push((idx, label));
    }
}

fn is_block_tag(tag: &str) -> bool {
    TAGS.contains(&tag) || matches!(tag, "pre" | "dt" | "dd" | "figcaption")
}

fn has_ancestor_tag(node: &RawNode, nodes: &[RawNode], tag: &str) -> bool {
    let mut parent = node.parent;
    while let Some(p) = parent {
        if nodes[p].tag == tag {
            return true;
        }
        parent = nodes[p].parent;
    }
    false
}

fn has_ancestor_any(node: &RawNode, nodes: &[RawNode], tags: &[&str]) -> bool {
    let mut parent = node.parent;
    while let Some(p) = parent {
        if tags.contains(&nodes[p].tag.as_str()) {
            return true;
        }
        parent = nodes[p].parent;
    }
    false
}

fn clean_text(raw: &str) -> String {
    let mut decoded = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        decoded.push_str(&rest[..amp]);
        let after = &rest[amp..];
        let Some(semi) = after.find(';') else {
            decoded.push_str(after);
            rest = "";
            break;
        };
        if semi > 12 {
            decoded.push('&');
            rest = &after[1..];
            continue;
        }
        let entity = &after[1..semi];
        let replacement = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" | "#160" => Some(' '),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                u32::from_str_radix(&entity[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
            }
            _ if entity.starts_with('#') => entity[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        };
        if let Some(ch) = replacement {
            decoded.push(ch);
        } else {
            decoded.push_str(&after[..=semi]);
        }
        rest = &after[semi + 1..];
    }
    decoded.push_str(rest);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[allow(clippy::too_many_arguments)]
fn block_features(
    b: &BlockInfo,
    prev: Option<&BlockInfo>,
    next: Option<&BlockInfo>,
    page_max: usize,
    page_median: f32,
    sibling_index: usize,
    sibling_count: usize,
    document_pos: f32,
) -> [f32; FEATURE_DIM] {
    let tag = b.tag.as_str();
    let class_id = b.class_id.as_str();
    let text = b.text.as_str();
    let chars = b.chars;
    let link_chars = b.link_chars;
    let direct_chars = b.direct_chars;
    let depth = b.depth;
    let ancestor_article = b.ancestor_article;
    let ancestor_main = b.ancestor_main;
    let ancestor_boiler = b.ancestor_boiler;
    let parent_tag = b.parent_tag.as_str();
    let mut f = [0.0f32; FEATURE_DIM];
    let tag_idx = TAGS.iter().position(|&t| t == tag).unwrap_or(TAGS.len());
    f[tag_idx] = 1.0;
    let words = text.split_whitespace().collect::<Vec<_>>();
    // One scan for every character-class statistic (the old code re-scanned the
    // whole block for each of these).
    let (mut punct, mut upper, mut digits) = (0usize, 0usize, 0usize);
    let (mut n_period, mut n_comma, mut n_semi) = (0usize, 0usize, 0usize);
    let (mut n_colon, mut n_question, mut n_exclam) = (0usize, 0usize, 0usize);
    let (mut nav_sep, mut non_ascii, mut whitespace) = (0usize, 0usize, 0usize);
    let (mut quotes, mut parens) = (0usize, 0usize);
    for c in text.chars() {
        match c {
            '.' => {
                n_period += 1;
                punct += 1;
            }
            ',' => {
                n_comma += 1;
                punct += 1;
            }
            ';' => {
                n_semi += 1;
                punct += 1;
            }
            ':' => {
                n_colon += 1;
                punct += 1;
            }
            '!' => {
                n_exclam += 1;
                punct += 1;
            }
            '?' => {
                n_question += 1;
                punct += 1;
            }
            '|' | '»' | '•' | '·' | '›' => nav_sep += 1,
            '"' | '\'' | '“' | '”' | '‘' | '’' => quotes += 1,
            '(' | ')' | '[' | ']' => parens += 1,
            _ => {}
        }
        if c.is_uppercase() {
            upper += 1;
        }
        if c.is_ascii_digit() {
            digits += 1;
        }
        if !c.is_ascii() {
            non_ascii += 1;
        }
        if c.is_whitespace() {
            whitespace += 1;
        }
    }
    let denom = chars.max(1) as f32;
    let link_density = link_chars as f32 / denom;
    let punct_density = punct as f32 / denom;
    let log_chars = (chars as f32 + 1.0).ln() / 4096.0f32.ln();
    let log_words = (words.len() as f32 + 1.0).ln() / 512.0f32.ln();
    f[18] = log_chars.min(1.0);
    f[19] = log_words.min(1.0);
    f[20] = link_density.clamp(0.0, 1.0);
    f[21] = (punct_density * 4.0).min(1.0);
    f[22] = (depth as f32 / 16.0).min(1.0);
    f[23] = document_pos;
    f[24] = (upper as f32 / denom * 2.0).min(1.0);
    f[25] = (digits as f32 / denom * 2.0).min(1.0);
    f[26] = if words.is_empty() {
        0.0
    } else {
        (words.iter().map(|w| w.chars().count()).sum::<usize>() as f32 / words.len() as f32 / 16.0)
            .min(1.0)
    };
    f[27] = text
        .trim_end()
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '!' | '?')) as u8 as f32;
    let hints = class_id.to_ascii_lowercase();
    let boiler = BOILER_TOKENS
        .iter()
        .filter(|token| hints.contains(**token))
        .count();
    let content = CONTENT_TOKENS
        .iter()
        .filter(|token| hints.contains(**token))
        .count();
    f[28] = (boiler > 0) as u8 as f32;
    f[29] = (content > 0) as u8 as f32;
    f[30] = ancestor_article as u8 as f32;
    f[31] = ancestor_main as u8 as f32;
    f[32] = ancestor_boiler as u8 as f32;
    f[33] = matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6") as u8 as f32;
    f[34] = (tag == "li") as u8 as f32;
    f[35] = matches!(
        tag,
        "article" | "section" | "main" | "nav" | "footer" | "aside" | "header"
    ) as u8 as f32;
    f[36] = log_chars * (1.0 - link_density);
    f[37] = (log_chars * punct_density * 8.0).min(1.0);
    f[38] = (chars >= 48) as u8 as f32;
    f[39] = (chars >= 96) as u8 as f32;
    f[40] = (chars >= 192) as u8 as f32;
    f[41] = (words.len() >= 12) as u8 as f32;
    f[42] = (words.len() >= 24) as u8 as f32;
    f[43] = (words.len() >= 48) as u8 as f32;
    f[44] = (!class_id.trim().is_empty()) as u8 as f32;
    f[45] = (parent_tag == "p") as u8 as f32;
    f[46] = (parent_tag == "li") as u8 as f32;
    f[47] = matches!(parent_tag, "article" | "main") as u8 as f32;
    f[48] = matches!(parent_tag, "nav" | "footer" | "aside" | "header") as u8 as f32;
    f[49] = direct_chars as f32 / denom;
    f[50] = log_chars * (1.0 - link_density);
    for token in BOILER_TOKENS.iter().filter(|token| hints.contains(**token)) {
        f[51 + (fnv1a(token) % 4) as usize] = 1.0;
    }
    for token in CONTENT_TOKENS
        .iter()
        .filter(|token| hints.contains(**token))
    {
        f[55 + (fnv1a(token) % 4) as usize] = 1.0;
    }
    f[59] = 1.0;
    f[60] = (link_density > 0.8 && chars < 96) as u8 as f32;
    f[61] = (chars >= 96 && link_density < 0.1 && punct > 0) as u8 as f32;
    f[62] = text.trim_end().ends_with(':') as u8 as f32;
    f[63] = (link_density > 0.5) as u8 as f32;

    // ---- v4 enrichment (64..127) ----
    let words_lc: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
    let stop_n = words_lc
        .iter()
        .filter(|w| STOPWORDS.contains(&w.as_str()))
        .count();
    f[64] = stop_n as f32 / words.len().max(1) as f32;
    f[65] = ((stop_n as f32 + 1.0).ln() / 32.0f32.ln()).min(1.0);
    f[66] = text
        .chars()
        .find(|c| c.is_alphanumeric())
        .is_some_and(|c| c.is_uppercase()) as u8 as f32;
    f[67] = (words.len() >= 8) as u8 as f32;
    let sentences = n_period + n_question + n_exclam;
    f[68] = ((sentences as f32 + 1.0).ln() / 64.0f32.ln()).min(1.0);
    f[69] = (words.len() as f32 / (sentences + 1) as f32 / 64.0).min(1.0);
    f[70] = (n_period as f32 / denom * 4.0).min(1.0);
    f[71] = (n_comma as f32 / denom * 4.0).min(1.0);
    f[72] = (n_semi as f32 / denom * 8.0).min(1.0);
    f[73] = (n_colon as f32 / denom * 8.0).min(1.0);
    f[74] = (n_question as f32 / denom * 8.0).min(1.0);
    f[75] = (n_exclam as f32 / denom * 8.0).min(1.0);
    f[76] = (nav_sep as f32 / denom * 4.0).min(1.0);
    let unique = words_lc.iter().collect::<HashSet<_>>().len();
    let uniq_ratio = unique as f32 / words.len().max(1) as f32;
    f[77] = uniq_ratio;
    f[78] = 1.0 - uniq_ratio;
    let numeric = words
        .iter()
        .filter(|w| w.chars().any(|c| c.is_ascii_digit()))
        .count();
    f[79] = ((numeric as f32 + 1.0).ln() / 32.0f32.ln()).min(1.0);
    f[80] = words.iter().any(|w| {
        let digits = w.trim_matches(|c: char| !c.is_ascii_digit());
        digits.len() == 4
            && digits
                .parse::<u32>()
                .map(|y| (1900..=2100).contains(&y))
                .unwrap_or(false)
    }) as u8 as f32;
    f[81] = text
        .chars()
        .any(|c| matches!(c, '$' | '€' | '£' | '₺' | '¥')) as u8 as f32;
    f[82] = (text.contains('@') || text.chars().filter(|c| c.is_ascii_digit()).count() >= 7) as u8
        as f32;
    f[83] = (text.contains(':') && words.len() >= 3) as u8 as f32;
    f[84] = text
        .chars()
        .any(|c| matches!(c, '•' | '·' | '▪' | '◦' | '‣')) as u8 as f32;
    f[85] = non_ascii as f32 / denom;
    f[86] = whitespace as f32 / denom;
    f[87] = (quotes as f32 / denom * 4.0).min(1.0);
    f[88] = (parens as f32 / denom * 4.0).min(1.0);
    f[89] = ((b.child_count as f32 + 1.0).ln() / 64.0f32.ln()).min(1.0);
    f[90] = b.ancestor_nav as u8 as f32;
    f[91] = b.ancestor_header as u8 as f32;
    f[92] = b.ancestor_footer as u8 as f32;
    f[93] = b.ancestor_aside as u8 as f32;
    f[94] = b.ancestor_form as u8 as f32;
    f[95] = b.ancestor_table as u8 as f32;
    f[96] = (parent_tag == "div") as u8 as f32;
    f[97] = (parent_tag == "section") as u8 as f32;
    f[98] = (parent_tag == "nav") as u8 as f32;
    f[99] = (parent_tag == "footer") as u8 as f32;
    f[100] = (parent_tag == "header") as u8 as f32;
    let pmax = page_max.max(1) as f32;
    let signed = |v: f32| (0.5 + 0.5 * v).clamp(0.0, 1.0);
    f[101] = prev
        .map(|p| signed((chars as f32 - p.chars as f32) / pmax))
        .unwrap_or(0.5);
    f[102] = next
        .map(|p| signed((chars as f32 - p.chars as f32) / pmax))
        .unwrap_or(0.5);
    f[103] = prev
        .map(|p| signed(link_density - p.link_chars as f32 / p.chars.max(1) as f32))
        .unwrap_or(0.5);
    f[104] = next
        .map(|p| signed(link_density - p.link_chars as f32 / p.chars.max(1) as f32))
        .unwrap_or(0.5);
    f[105] = prev.map(|p| (p.tag == tag) as u8 as f32).unwrap_or(0.0);
    f[106] = next.map(|p| (p.tag == tag) as u8 as f32).unwrap_or(0.0);
    f[107] = prev.map(|p| (p.depth == depth) as u8 as f32).unwrap_or(0.0);
    f[108] = next.map(|p| (p.depth == depth) as u8 as f32).unwrap_or(0.0);
    f[109] = chars as f32 / pmax;
    f[110] = (chars as f32 / (page_median + 1.0)).min(1.0);
    f[111] = if sibling_count > 1 {
        sibling_index as f32 / (sibling_count - 1) as f32
    } else {
        0.0
    };
    f[112] = (sibling_index == 0) as u8 as f32;
    f[113] = (sibling_index + 1 == sibling_count) as u8 as f32;
    f[114] = ((b.link_count as f32 + 1.0).ln() / 512.0f32.ln()).min(1.0);
    f[115] = (link_chars as f32 / b.link_count.max(1) as f32 / 64.0).min(1.0);
    f[116] = (chars as f32 / b.content_len.max(1) as f32).min(1.0);
    for token in BOILER_TOKENS.iter().filter(|token| hints.contains(**token)) {
        f[117 + (fnv1a(token) % 4) as usize] = 1.0;
    }
    for token in CONTENT_TOKENS
        .iter()
        .filter(|token| hints.contains(**token))
    {
        f[121 + (fnv1a(token) % 4) as usize] = 1.0;
    }
    f[125] = [
        "byline",
        "author",
        "date",
        "timestamp",
        "published",
        "dateline",
    ]
    .iter()
    .any(|k| hints.contains(k)) as u8 as f32;
    f[126] = ["caption", "credit", "photo", "image", "figure"]
        .iter()
        .any(|k| hints.contains(k)) as u8 as f32;
    f[127] = (tag == "p" && chars >= 96 && link_density < 0.15) as u8 as f32;
    f
}

fn fnv1a(s: &str) -> u32 {
    s.bytes().fold(0x811c9dc5u32, |h, b| {
        (h ^ b as u32).wrapping_mul(0x01000193)
    })
}

#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn normal(&mut self) -> f32 {
        let u = self.next_f32().max(1e-7);
        let v = self.next_f32();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }

    pub fn pick(&mut self, n: usize) -> usize {
        self.next_u32() as usize % n
    }
}

const TOPICS: [&str; 12] = [
    "coastal wetlands",
    "library archives",
    "night trains",
    "urban gardens",
    "open hardware",
    "mountain ecology",
    "public transit",
    "local ceramics",
    "renewable energy",
    "independent cinema",
    "community radio",
    "restoration ecology",
];
const SENTENCES: [&str; 16] = [
    "Researchers recorded the changes over several seasons and compared them with earlier surveys.",
    "The team published its methods so that other groups could reproduce the measurements.",
    "Residents said the project made ordinary routines easier without displacing existing services.",
    "A closer look at the records reveals a gradual trend rather than a sudden transformation.",
    "The organizers expect to revise the plan after another round of public consultation.",
    "Volunteers contributed time, equipment, and detailed observations from the surrounding area.",
    "The report identifies practical limitations and avoids promising a universal solution.",
    "Several small experiments provided stronger evidence than the initial demonstration alone.",
    "The design favors durable materials, clear documentation, and straightforward maintenance.",
    "Participants described both the benefits and the trade-offs in follow-up interviews.",
    "Careful preservation of the original samples allowed an independent review of the findings.",
    "The next phase will test whether the approach remains effective at a larger scale.",
    "Local knowledge proved especially useful when the official map omitted older paths.",
    "The final version includes corrections suggested by readers and subject specialists.",
    "Although the early results are encouraging, the long-term effects remain uncertain.",
    "A public repository contains the supporting tables, notes, and historical photographs.",
];

/// `(train, validation, example HTML pages)` returned by the generator.
pub type GeneratedSplit = (Dataset, Dataset, Vec<(usize, String)>);

/// Generate deterministic synthetic pages. Validation uses four layout families
/// absent from training, while labels are inherited only from `data-label`
/// attributes and are never included among the 64 model inputs.
pub fn generate_dataset(
    train_docs: usize,
    val_docs: usize,
    seed: u64,
) -> Result<GeneratedSplit, String> {
    if train_docs == 0 || val_docs == 0 {
        return Err("train and validation document counts must be positive".into());
    }
    let mut train = Vec::with_capacity(train_docs);
    let mut rng = Rng::new(seed);
    for i in 0..train_docs {
        let html = synthetic_page(&mut rng, i, false);
        let doc = parse_document(&html, format!("train_{i:05}"))?;
        ensure_labeled(&doc)?;
        train.push(doc);
    }
    let mut val = Vec::with_capacity(val_docs);
    let mut examples = Vec::new();
    for i in 0..val_docs {
        let html = synthetic_page(&mut rng, i, true);
        let doc = parse_document(&html, format!("val_{i:05}"))?;
        ensure_labeled(&doc)?;
        if i < 3 {
            examples.push((i, html));
        }
        val.push(doc);
    }
    Ok((Dataset { docs: train }, Dataset { docs: val }, examples))
}

fn ensure_labeled(doc: &Document) -> Result<(), String> {
    if doc.blocks.len() < 8 {
        return Err(format!(
            "{} yielded only {} blocks",
            doc.name,
            doc.blocks.len()
        ));
    }
    if doc.blocks.iter().any(|b| b.label.is_none()) {
        return Err(format!("{} contains an unlabeled block", doc.name));
    }
    if doc.blocks.iter().all(|b| b.label == Some(0))
        || doc.blocks.iter().all(|b| b.label == Some(1))
    {
        return Err(format!("{} contains only one class", doc.name));
    }
    Ok(())
}

fn synthetic_page(rng: &mut Rng, index: usize, held_out: bool) -> String {
    let topic = TOPICS[rng.pick(TOPICS.len())];
    let title = format!("A field report on {topic}");
    let nav_class = if held_out {
        "utility-links"
    } else {
        "nav-menu"
    };
    let boiler_class = if held_out {
        "rail-module"
    } else {
        "sidebar-related"
    };
    let content_class = match rng.pick(4) {
        0 => "article-body",
        1 => "post-content",
        2 => "story-body",
        _ => "entry-content",
    };
    let mut out = String::from("<!doctype html><html><head><title>Example</title>");
    out.push_str(
        "<style>.hidden{display:none}</style><script>console.log('noise')</script></head><body>",
    );
    out.push_str(&format!(
        "<header data-label=\"0\" class=\"masthead\"><div class=\"brand\">Field Notes</div><nav class=\"{nav_class}\"><ul>"
    ));
    for label in ["Home", "Latest stories", "Topics", "About us", "Contact"] {
        out.push_str(&format!(
            "<li><a href=\"/{}\">{label}</a></li>",
            label.replace(' ', "-")
        ));
    }
    out.push_str("</ul></nav></header>");
    if index.is_multiple_of(3) {
        out.push_str("<div data-label=\"0\" class=\"cookie-banner\"><p>We use cookies to improve your experience. Accept all cookies.</p></div>");
    }
    if held_out {
        match index % 4 {
            0 => out.push_str(&format!("<main data-label=\"1\" class=\"{content_class}\"><section class=\"longform\">")),
            1 => out.push_str(&format!("<div data-label=\"1\" class=\"documentation-page\"><main class=\"{content_class}\">")),
            2 => out.push_str(&format!("<main data-label=\"1\" class=\"{content_class}\"><div class=\"recipe-description\">")),
            _ => out.push_str(&format!("<article data-label=\"1\" class=\"magazine-story\"><section class=\"{content_class}\">")),
        }
    } else {
        match index % 4 {
            0 => out.push_str(&format!(
                "<article data-label=\"1\" class=\"news-post\"><div class=\"{content_class}\">"
            )),
            1 => out.push_str(&format!(
                "<main data-label=\"1\" class=\"{content_class}\"><article class=\"weblog-entry\">"
            )),
            2 => out.push_str(&format!(
                "<div data-label=\"1\" class=\"{content_class}\"><section class=\"story\">"
            )),
            _ => out.push_str(&format!(
                "<article data-label=\"1\" class=\"{content_class}\">"
            )),
        }
    }
    out.push_str(&format!("<h1>{title}</h1><h2>What the team learned</h2>"));
    let paragraphs = 8 + rng.pick(7);
    for pi in 0..paragraphs {
        if pi == 3 {
            out.push_str("<blockquote>Careful measurement and open records made the work useful beyond the original team.</blockquote>");
        }
        if pi == 5 {
            out.push_str("<ul><li>Document the baseline before changing the system.</li><li>Publish enough detail for an independent review.</li><li>Revisit uncertain findings as new evidence arrives.</li></ul>");
        }
        if pi == 4 && index.is_multiple_of(2) {
            out.push_str("<aside data-label=\"0\" class=\"inline-promo\"><p>Subscribe to our weekly newsletter for more updates.</p></aside>");
        }
        let mut paragraph = String::new();
        for si in 0..3 + rng.pick(2) {
            if si > 0 {
                paragraph.push(' ');
            }
            paragraph.push_str(SENTENCES[rng.pick(SENTENCES.len())]);
        }
        out.push_str(&format!("<p>{paragraph}</p>"));
    }
    if held_out {
        out.push_str(match index % 4 {
            0 => "</section></main>",
            1 => "</main></div>",
            2 => "</div></main>",
            _ => "</section></article>",
        });
    } else {
        out.push_str(match index % 4 {
            0 => "</div></article>",
            1 => "</article></main>",
            2 => "</section></div>",
            _ => "</article>",
        });
    }
    out.push_str(&format!(
        "<aside data-label=\"0\" class=\"{boiler_class}\"><h2>Related links</h2><ul>"
    ));
    for label in [
        "A popular recommendation",
        "Another related story",
        "Trending this week",
    ] {
        out.push_str(&format!("<li><a href=\"/related\">{label}</a></li>"));
    }
    out.push_str("</ul></aside><footer data-label=\"0\" class=\"site-footer\"><p>Copyright 2026 Field Notes. All rights reserved.</p><nav><ul><li><a href=\"/privacy\">Privacy policy</a></li><li><a href=\"/terms\">Terms of use</a></li></ul></nav></footer></body></html>");
    out
}

#[derive(Clone, Debug)]
pub struct CsrMatrix {
    pub layer: usize,
    pub matrix: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_offsets: Vec<u32>,
    pub block_ids: Vec<u16>,
    pub signs: Vec<u32>,
    pub alpha: Vec<f32>,
}

impl CsrMatrix {
    pub fn bytes(&self) -> usize {
        self.row_offsets.len() * 4
            + self.block_ids.len() * 2
            + self.signs.len() * 4
            + self.alpha.len() * 4
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let mut y = vec![0.0f32; self.rows];
        for (r, yv) in y.iter_mut().enumerate() {
            let a = self.alpha[r];
            let mut acc = 0.0f32;
            for pin in self.row_offsets[r] as usize..self.row_offsets[r + 1] as usize {
                let b = self.block_ids[pin] as usize;
                let word = self.signs[pin];
                for j in 0..BLOCK {
                    let xa = a * x[b * BLOCK + j];
                    let neg_bit = ((!word >> j) & 1) << 31;
                    acc += f32::from_bits(xa.to_bits() ^ neg_bit);
                }
            }
            *yv = acc;
        }
        y
    }
}

#[derive(Clone, Debug)]
pub struct CsrBundle {
    pub hidden: usize,
    pub ff: usize,
    pub layers: usize,
    pub ctx: usize,
    pub feature_dim: usize,
    pub dense: Vec<(String, Vec<f32>)>,
    pub matrices: Vec<CsrMatrix>,
}

impl CsrBundle {
    pub fn matrix(&self, layer: usize, matrix: usize) -> Result<&CsrMatrix, String> {
        self.matrices
            .iter()
            .find(|m| m.layer == layer && m.matrix == matrix)
            .ok_or_else(|| format!("missing CSR matrix L{layer} M{matrix}"))
    }

    pub fn tensor(&self, name: &str) -> Result<&[f32], String> {
        self.dense
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
            .ok_or_else(|| format!("missing CSR dense tensor {name}"))
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(CSR_MAGIC);
        for v in [
            self.hidden as u32,
            self.ff as u32,
            self.layers as u32,
            self.ctx as u32,
            self.feature_dim as u32,
            self.dense.len() as u32,
        ] {
            push_u32(&mut out, v);
        }
        for (name, values) in &self.dense {
            push_u32(&mut out, name.len() as u32);
            out.extend_from_slice(name.as_bytes());
            push_u32(&mut out, values.len() as u32);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        push_u32(&mut out, self.matrices.len() as u32);
        for m in &self.matrices {
            for v in [
                m.layer as u32,
                m.matrix as u32,
                m.rows as u32,
                m.cols as u32,
                m.row_offsets.len() as u32,
            ] {
                push_u32(&mut out, v);
            }
            for &v in &m.row_offsets {
                push_u32(&mut out, v);
            }
            push_u32(&mut out, m.block_ids.len() as u32);
            for &v in &m.block_ids {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &m.signs {
                push_u32(&mut out, v);
            }
            for &v in &m.alpha {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn save(&self, path: &Path) -> Result<usize, String> {
        let bytes = self.encode();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        std::fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(bytes.len())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut r = ByteReader::new(&data);
        if r.take(8)? != CSR_MAGIC.as_slice() {
            return Err("bad CSR bundle magic".into());
        }
        let hidden = r.u32()? as usize;
        let ff = r.u32()? as usize;
        let layers = r.u32()? as usize;
        let ctx = r.u32()? as usize;
        let feature_dim = r.u32()? as usize;
        let ndense = r.u32()? as usize;
        let mut dense = Vec::with_capacity(ndense);
        for _ in 0..ndense {
            let name = r.string()?;
            let n = r.u32()? as usize;
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(r.f32()?);
            }
            dense.push((name, values));
        }
        let nmats = r.u32()? as usize;
        let mut matrices = Vec::with_capacity(nmats);
        for _ in 0..nmats {
            let layer = r.u32()? as usize;
            let matrix = r.u32()? as usize;
            let rows = r.u32()? as usize;
            let cols = r.u32()? as usize;
            if rows == 0 || cols == 0 || !cols.is_multiple_of(BLOCK) {
                return Err("invalid CSR matrix shape".into());
            }
            let nro = r.u32()? as usize;
            if nro != rows + 1 {
                return Err("invalid CSR row-offset count".into());
            }
            let mut row_offsets = Vec::with_capacity(nro);
            for _ in 0..nro {
                row_offsets.push(r.u32()?);
            }
            let nb = r.u32()? as usize;
            let mut block_ids = Vec::with_capacity(nb);
            for _ in 0..nb {
                block_ids.push(u16::from_le_bytes(r.take(2)?.try_into().unwrap()));
            }
            if row_offsets.last().copied().unwrap_or(1) as usize != nb {
                return Err("CSR block count does not match row offsets".into());
            }
            if block_ids.iter().any(|&b| b as usize >= cols / BLOCK) {
                return Err("CSR block index out of bounds".into());
            }
            let mut signs = Vec::with_capacity(nb);
            for _ in 0..nb {
                signs.push(r.u32()?);
            }
            let mut alpha = Vec::with_capacity(rows);
            for _ in 0..rows {
                alpha.push(r.f32()?);
            }
            matrices.push(CsrMatrix {
                layer,
                matrix,
                rows,
                cols,
                row_offsets,
                block_ids,
                signs,
                alpha,
            });
        }
        if !r.is_empty() {
            return Err("trailing bytes in CSR bundle".into());
        }
        Ok(Self {
            hidden,
            ff,
            layers,
            ctx,
            feature_dim,
            dense,
            matrices,
        })
    }

    /// Run one document directly from CSR blocks and packed signs. No dense
    /// weight matrix is reconstructed for inference.
    pub fn predict(&self, doc: &Document) -> Result<Vec<f32>, String> {
        if self.feature_dim != FEATURE_DIM {
            return Err("CSR feature dimension mismatch".into());
        }
        if doc.blocks.len() > self.ctx {
            return Err(format!(
                "document has {} blocks, ctx is {}",
                doc.blocks.len(),
                self.ctx
            ));
        }
        let h = self.hidden;
        let n = doc.blocks.len();
        let mut x = vec![0.0f32; n * h];
        for (r, block) in doc.blocks.iter().enumerate() {
            let y = self.matrix(0, 0)?.forward(&block.features);
            x[r * h..(r + 1) * h].copy_from_slice(&y);
        }
        for li in 0..self.layers {
            let norm = self.tensor(&format!("L{li}.norm"))?;
            let (normed, _) = rms_norm_rows(&x, h, norm);
            let mixed = context_rows(&normed, n, h);
            let mut ctx = vec![0.0; n * h];
            for r in 0..n {
                let y = self.matrix(li + 1, 0)?.forward(&mixed[r * h..(r + 1) * h]);
                ctx[r * h..(r + 1) * h].copy_from_slice(&y);
            }
            let mut pre = vec![0.0; n * self.ff];
            for r in 0..n {
                let y = self.matrix(li + 1, 1)?.forward(&ctx[r * h..(r + 1) * h]);
                for (j, v) in y.into_iter().enumerate() {
                    pre[r * self.ff + j] = v;
                }
            }
            let hid = pre.iter().map(|&v| silu(v)).collect::<Vec<_>>();
            let mut next = x.clone();
            for r in 0..n {
                let y = self
                    .matrix(li + 1, 2)?
                    .forward(&hid[r * self.ff..(r + 1) * self.ff]);
                for j in 0..h {
                    next[r * h + j] += y[j];
                }
            }
            x = next;
        }
        let final_norm = self.tensor("norm_final")?;
        let (xf, _) = rms_norm_rows(&x, h, final_norm);
        let head = self.tensor("head")?;
        let bias = self.tensor("bias")?[0];
        // Page-pooled conditioning (v7+ bundles): head cols =
        // h + feature_dim + 2*h (segment mean+max of xf appended).
        // Older bundles have exactly h + feature_dim cols.
        let pmean: Vec<f32> = (0..h)
            .map(|i| xf.iter().skip(i).step_by(h).sum::<f32>() / n.max(1) as f32)
            .collect();
        let pmax: Vec<f32> = (0..h)
            .map(|i| {
                xf.iter()
                    .skip(i)
                    .step_by(h)
                    .fold(f32::NEG_INFINITY, |a, &v| a.max(v))
            })
            .collect();
        let pooled = head.len() == 3 * h + self.feature_dim;
        let mut logits = Vec::with_capacity(n);
        for (r, block) in doc.blocks.iter().enumerate() {
            let row = &xf[r * h..(r + 1) * h];
            let mut z = bias;
            for (i, v) in row.iter().enumerate() {
                z += head[i] * v;
            }
            for (i, v) in block.features.iter().enumerate() {
                z += head[h + i] * v;
            }
            if pooled {
                let off = h + self.feature_dim;
                for i in 0..h {
                    z += head[off + i] * pmean[i] + head[off + h + i] * pmax[i];
                }
            }
            logits.push(z);
        }
        Ok(logits)
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn rms_norm_rows(x: &[f32], h: usize, gain: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = x.len() / h;
    let mut out = vec![0.0; x.len()];
    let mut rstd = vec![0.0; n];
    for r in 0..n {
        let row = &x[r * h..(r + 1) * h];
        let ss = row.iter().map(|v| v * v).sum::<f32>() / h as f32;
        let inv = (ss + 1e-5).sqrt().recip();
        rstd[r] = inv;
        for j in 0..h {
            out[r * h + j] = row[j] * inv * gain[j];
        }
    }
    (out, rstd)
}

fn context_rows(x: &[f32], n: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for r in 0..n {
        let lo = r.saturating_sub(1);
        let hi = (r + 2).min(n);
        let count = (hi - lo) as f32;
        for j in 0..h {
            let mut acc = 0.0;
            for rr in lo..hi {
                acc += x[rr * h + j];
            }
            out[r * h + j] = acc / count;
        }
    }
    out
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Metrics {
    pub true_positive: usize,
    pub true_negative: usize,
    pub false_positive: usize,
    pub false_negative: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub accuracy: f64,
    pub bce: f64,
    pub nodes: usize,
}

pub fn metrics(docs: &[Document], logits: &[Vec<f32>], threshold: f32) -> Result<Metrics, String> {
    if docs.len() != logits.len() {
        return Err("document/logit count mismatch".into());
    }
    let mut m = Metrics::default();
    let mut loss = 0.0f64;
    for (doc, scores) in docs.iter().zip(logits) {
        if doc.blocks.len() != scores.len() {
            return Err("node/logit count mismatch".into());
        }
        for (block, &z) in doc.blocks.iter().zip(scores) {
            let Some(y) = block.label else {
                continue;
            };
            let p = sigmoid(z);
            let pred = (p >= threshold) as u8;
            match (y, pred) {
                (1, 1) => m.true_positive += 1,
                (0, 0) => m.true_negative += 1,
                (0, 1) => m.false_positive += 1,
                (1, 0) => m.false_negative += 1,
                _ => return Err("invalid label during evaluation".into()),
            }
            let yf = y as f64;
            loss += z.max(0.0) as f64 - z as f64 * yf + (-z.abs() as f64).exp().ln_1p();
            m.nodes += 1;
        }
    }
    m.precision = m.true_positive as f64 / (m.true_positive + m.false_positive).max(1) as f64;
    m.recall = m.true_positive as f64 / (m.true_positive + m.false_negative).max(1) as f64;
    m.f1 = 2.0 * m.precision * m.recall / (m.precision + m.recall).max(1e-30);
    m.accuracy = (m.true_positive + m.true_negative) as f64 / m.nodes.max(1) as f64;
    m.bce = loss / m.nodes.max(1) as f64;
    Ok(m)
}

pub fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

pub fn kept_text(doc: &Document, logits: &[f32], threshold: f32) -> String {
    doc.blocks
        .iter()
        .zip(logits)
        .filter(|&(_, &z)| sigmoid(z) >= threshold)
        .map(|(b, _)| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

// ---------------------------------------------------------------------------
// Block-label alignment (raw v3 rule + optional denoising)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct AlignReport {
    pub positive: usize,
    pub negative: usize,
    pub masked: usize,
    pub flipped_0_to_1: usize,
    pub flipped_1_to_0: usize,
    /// Up to 15 `index old->new ... text` samples for the report.
    pub examples: Vec<String>,
}

pub fn normalize_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else {
            out.push(' ');
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn count_tokens(norm: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for tok in norm.split_whitespace() {
        *counts.entry(tok.to_string()).or_insert(0) += 1;
    }
    counts
}

fn overlap_fraction(tokens: &[String], reference: &HashMap<String, usize>) -> f32 {
    let mut local: HashMap<&str, usize> = HashMap::new();
    let mut inter = 0usize;
    for tok in tokens {
        let e = local.entry(tok.as_str()).or_insert(0);
        *e += 1;
        if *e <= reference.get(tok).copied().unwrap_or(0) {
            inter += 1;
        }
    }
    inter as f32 / tokens.len().max(1) as f32
}

/// Longest contiguous match of `needle` inside `hay[from..from+limit]`.
fn find_span(
    hay: &[String],
    needle: &[String],
    from: usize,
    limit: usize,
) -> Option<(usize, usize)> {
    if needle.is_empty() || from >= hay.len() {
        return None;
    }
    let end = (from + limit).min(hay.len());
    let anchor = needle.len().min(8);
    if end < anchor {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for start in from..=end - anchor {
        if hay[start] != needle[0] {
            continue;
        }
        if hay[start..start + anchor] != needle[..anchor] {
            continue;
        }
        let mut k = anchor;
        while k < needle.len() && start + k < hay.len() && hay[start + k] == needle[k] {
            k += 1;
        }
        if best.is_none_or(|(_, bk)| k > bk) {
            best = Some((start, k));
        }
        if k == needle.len() {
            break;
        }
    }
    best
}

/// Labels DOM blocks against the ground-truth article body.
///
/// `denoise = false` reproduces the v3 rule exactly. `denoise = true` uses
/// sequential span matching, a short-string / boilerplate-ancestor guard, and
/// masks genuinely ambiguous blocks (`label = None`). Flip counts compare
/// against the labels already present on the blocks, so run the raw pass first.
pub fn align_block_labels(
    doc: &mut Document,
    main_content: &str,
    title: Option<&str>,
    denoise: bool,
) -> AlignReport {
    let main_norm = normalize_text(main_content);
    let main_counts = count_tokens(&main_norm);
    let main_tokens: Vec<String> = main_norm.split_whitespace().map(str::to_string).collect();
    let title_norm = normalize_text(title.unwrap_or(""));
    let title_counts = count_tokens(&title_norm);
    let before: Vec<Option<u8>> = doc.blocks.iter().map(|b| b.label).collect();
    let mut report = AlignReport::default();
    let mut cursor = 0usize;
    for (bi, block) in doc.blocks.iter_mut().enumerate() {
        let norm = normalize_text(&block.text);
        let tokens: Vec<String> = norm.split_whitespace().map(str::to_string).collect();
        if tokens.is_empty() {
            block.label = Some(0);
            report.negative += 1;
            continue;
        }
        let overlap = overlap_fraction(&tokens, &main_counts);
        let substring = norm.len() >= 20 && main_norm.contains(&norm);
        let title_match = matches!(block.tag.as_str(), "h1" | "h2" | "h3")
            && tokens.len() >= 2
            && overlap_fraction(&tokens, &title_counts) >= 0.8;
        let raw_keep = substring
            || (tokens.len() >= 5 && overlap >= 0.5)
            || (tokens.len() >= 3 && overlap >= 0.8)
            || title_match;
        let mut span_frac = 0.0f32;
        let new_label = if !denoise {
            Some(u8::from(raw_keep))
        } else {
            let in_boiler = block.features[32] > 0.5
                || block.features[90] > 0.5
                || block.features[91] > 0.5
                || block.features[92] > 0.5
                || block.features[93] > 0.5;
            let span = find_span(&main_tokens, &tokens, cursor, 320);
            let span_len = span.map(|(_, k)| k).unwrap_or(0);
            span_frac = span_len as f32 / tokens.len() as f32;
            let keep = title_match
                || (tokens.len() >= 4 && span_frac >= 0.6 && !(in_boiler && tokens.len() < 8))
                || (tokens.len() >= 6 && overlap >= 0.75)
                || (tokens.len() >= 3 && span_frac >= 1.0 && !in_boiler);
            if keep && let Some((start, k)) = span {
                cursor = (start + k).min(main_tokens.len());
            }
            let ambiguous = !keep
                && tokens.len() >= 3
                && ((0.25..=0.55).contains(&overlap) || (span_len > 0 && overlap >= 0.5));
            if keep {
                Some(1)
            } else if ambiguous {
                None
            } else {
                Some(0)
            }
        };
        match (before[bi], new_label) {
            (Some(0), Some(1)) => report.flipped_0_to_1 += 1,
            (Some(1), Some(0)) => report.flipped_1_to_0 += 1,
            _ => {}
        }
        if new_label.is_none() {
            report.masked += 1;
        }
        if (before[bi] != new_label) && report.examples.len() < 15 {
            let text: String = block.text.chars().take(70).collect();
            report.examples.push(format!(
                "block {bi}: {:?} -> {:?} overlap={overlap:.2} span={span_frac:.2} <{}> {text}",
                before[bi], new_label, block.tag
            ));
        }
        block.label = new_label;
        match new_label {
            Some(1) => report.positive += 1,
            Some(0) => report.negative += 1,
            _ => {}
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_skips_scripts_and_duplicate_containers() {
        let doc = parse_document(
            "<html><body><script>bad script text</script><article data-label=\"1\"><h1>A &amp; B</h1><p>Hello <a href=\"/\">linked</a> world.</p></article><nav data-label=\"0\"><ul><li><a href=\"/\">Menu</a></li></ul></nav></body></html>",
            "test",
        )
        .unwrap();
        assert_eq!(doc.blocks.len(), 3);
        assert_eq!(doc.blocks[0].text, "A & B");
        assert_eq!(doc.blocks[1].text, "Hello linked world.");
        assert_eq!(doc.blocks[1].label, Some(1));
        assert_eq!(doc.blocks[2].label, Some(0));
        assert!(doc.blocks.iter().all(|b| !b.text.contains("script text")));
        assert!(doc.blocks[1].features[20] > 0.0);
    }

    #[test]
    fn generated_split_is_labeled_balanced_and_held_out() {
        let (train, val, examples) = generate_dataset(8, 4, 7).unwrap();
        for ds in [&train, &val] {
            let stats = ds.stats();
            assert!(stats.positive > 0);
            assert!(stats.negative > 0);
            assert!(
                ds.docs
                    .iter()
                    .flat_map(|d| &d.blocks)
                    .all(|b| b.label.is_some())
            );
            assert!(
                ds.docs
                    .iter()
                    .flat_map(|d| &d.blocks)
                    .all(|b| b.features.iter().all(|v| v.is_finite()))
            );
        }
        assert_eq!(examples.len(), 3);
        assert!(examples[0].1.contains("longform"));
        assert!(examples[1].1.contains("documentation-page"));
        assert!(examples[2].1.contains("recipe-description"));
    }

    #[test]
    fn dataset_roundtrip_preserves_bits_and_text() {
        let (train, _, _) = generate_dataset(2, 1, 9).unwrap();
        let path =
            std::env::temp_dir().join(format!("tetra_html_dataset_{}.bin", std::process::id()));
        train.save(&path).unwrap();
        let loaded = Dataset::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(loaded.docs.len(), train.docs.len());
        for (a, b) in train.docs.iter().zip(&loaded.docs) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.blocks.len(), b.blocks.len());
            for (x, y) in a.blocks.iter().zip(&b.blocks) {
                assert_eq!(x.text, y.text);
                assert_eq!(x.label, y.label);
                for (&u, &v) in x.features.iter().zip(&y.features) {
                    assert_eq!(u.to_bits(), v.to_bits());
                }
            }
        }
    }

    #[test]
    fn windows_cover_every_block_and_aggregate() {
        let (_, val, _) = generate_dataset(1, 1, 11).unwrap();
        let doc = &val.docs[0];
        let wins = make_windows(doc, 16, 8).unwrap();
        assert!(wins.len() > 1);
        for (start, end, w) in &wins {
            assert_eq!(end - start, w.blocks.len());
            assert!(*end <= doc.blocks.len());
        }
        assert_eq!(wins[0].0, 0);
        assert_eq!(wins.last().unwrap().1, doc.blocks.len());
        let logits: Vec<Vec<f32>> = wins
            .iter()
            .map(|(s, e, _)| (0..(e - s)).map(|j| (s + j) as f32).collect())
            .collect();
        let agg = aggregate_window_logits(&wins, &logits, doc.blocks.len()).unwrap();
        for (i, v) in agg.iter().enumerate() {
            assert_eq!(*v, i as f32);
        }
    }

    #[test]
    fn csr_sign_packing_roundtrip_is_exact() {
        let m = CsrMatrix {
            layer: 0,
            matrix: 0,
            rows: 1,
            cols: 32,
            row_offsets: vec![0, 1],
            block_ids: vec![0],
            signs: vec![0xaaaa_5555],
            alpha: vec![0.25],
        };
        let x = (0..32).map(|i| i as f32 / 31.0).collect::<Vec<_>>();
        let y = m.forward(&x);
        let expected = (0..32).fold(0.0f32, |acc, j| {
            let v = 0.25 * x[j];
            acc + if 0xaaaa_5555u32 & (1 << j) != 0 {
                v
            } else {
                -v
            }
        });
        assert_eq!(y[0].to_bits(), expected.to_bits());
    }
}
