//! Streaming output parsers for stop sequences, reasoning blocks, and tool calls.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id() -> String {
    let n = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("call_loopy_{n:08x}")
}

/// Most stop sequences one request may carry. `StopBuffer` searches the pending text for
/// every stop on each token, so the list has to stay short.
pub const MAX_STOP_SEQUENCES: usize = 16;
/// Longest stop sequence in bytes.
pub const MAX_STOP_SEQUENCE_BYTES: usize = 256;

/// Checks a request's stop list against the limits above. The error text is for the client.
pub fn check_stop_sequences(stops: &[String]) -> Result<(), String> {
    if stops.iter().any(String::is_empty) {
        return Err("Stop sequences cannot be empty strings.".into());
    }
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err(format!(
            "Too many stop sequences: {} given, at most {MAX_STOP_SEQUENCES} allowed.",
            stops.len()
        ));
    }
    if let Some(long) = stops.iter().find(|s| s.len() > MAX_STOP_SEQUENCE_BYTES) {
        return Err(format!(
            "Stop sequence too long: {} bytes, at most {MAX_STOP_SEQUENCE_BYTES} allowed.",
            long.len()
        ));
    }
    Ok(())
}

/// Buffers streaming text across chunk boundaries to strip stop sequences cleanly.
///
/// Callers check the list with `check_stop_sequences` first, so the duplicate scan in
/// `new` and the per-token searches in `push` work on at most `MAX_STOP_SEQUENCES` entries.
#[derive(Debug, Clone)]
pub struct StopBuffer {
    stops: Vec<String>,
    pending: String,
}

impl StopBuffer {
    pub fn new(stops: Vec<String>) -> Self {
        let mut clean = Vec::new();
        for s in stops {
            if !s.is_empty() && !clean.contains(&s) {
                clean.push(s);
            }
        }
        Self {
            stops: clean,
            pending: String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (piece.to_string(), None);
        }
        self.pending.push_str(piece);

        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop) {
                let replace = match earliest {
                    Some((cur, _)) => pos < cur,
                    None => true,
                };
                if replace {
                    earliest = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, matched)) = earliest {
            let emit = self.pending[..pos].to_string();
            let matched = matched.to_string();
            self.pending.clear();
            return (emit, Some(matched));
        }

        let keep = longest_tag_prefix_suffix(
            &self.pending,
            &self.stops.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        let safe_end = self.pending.len().saturating_sub(keep);
        if safe_end == 0 {
            return (String::new(), None);
        }
        let emit = self.pending[..safe_end].to_string();
        self.pending.drain(..safe_end);
        (emit, None)
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        let out = match earliest {
            Some(pos) => self.pending[..pos].to_string(),
            None => std::mem::take(&mut self.pending),
        };
        self.pending.clear();
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Content,
    ToolCall,
}

/// Incremental state-machine parser for Qwen4 and Gemma 4 thinking + tool calls.
///
/// Handles:
/// - Qwen4 `<think>...</think>` (including when `<think>` was already part of the prompt)
/// - Gemma 4 `<|channel>thought\n...<channel|>`
/// - Qwen4 XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
/// - JSON `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
#[derive(Debug, Clone)]
pub struct AssistantOutputParser {
    mode: ParserMode,
    buf: String,
    tool_schemas: HashMap<String, Value>,
    after_block_ws: bool,
    emitted_content_since_block: bool,
    expect_optional_newline: bool,
}

impl AssistantOutputParser {
    pub fn new(initially_thinking: bool, tool_schemas: HashMap<String, Value>) -> Self {
        Self {
            mode: if initially_thinking {
                ParserMode::Thinking
            } else {
                ParserMode::Content
            },
            buf: String::new(),
            tool_schemas,
            after_block_ws: !initially_thinking,
            emitted_content_since_block: false,
            expect_optional_newline: false,
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<ParsedEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        let mut events = Vec::new();
        self.drain(&mut events);
        events
    }

    pub fn finish(&mut self) -> Vec<ParsedEvent> {
        let mut events = Vec::new();
        self.drain(&mut events);

        let rem = std::mem::take(&mut self.buf);
        if !rem.is_empty() {
            match self.mode {
                ParserMode::Thinking => push_reasoning(&mut events, &rem),
                ParserMode::Content => self.emit_content_text(&mut events, &rem),
                ParserMode::ToolCall => {
                    if let Some(tc) = self.try_parse_tool_call(&rem) {
                        events.push(ParsedEvent::ToolCall(tc));
                    } else {
                        // Incomplete malformed `<tool_call>` truncated at max_tokens: surface verbatim.
                        self.emit_content_text(&mut events, &format!("<tool_call>{rem}"));
                    }
                }
            }
        }
        events
    }

    fn drain(&mut self, events: &mut Vec<ParsedEvent>) {
        loop {
            if self.buf.is_empty() {
                break;
            }

            if self.expect_optional_newline {
                if self.buf.starts_with("\r\n") {
                    self.buf.drain(..2);
                    self.expect_optional_newline = false;
                } else if self.buf.starts_with('\n') {
                    self.buf.drain(..1);
                    self.expect_optional_newline = false;
                } else if self.buf == "\r" {
                    break;
                } else {
                    self.expect_optional_newline = false;
                }
                if self.buf.is_empty() {
                    break;
                }
            }

            match self.mode {
                ParserMode::Thinking => {
                    const THINK_CLOSE_TAGS: &[&str] = &["</think>", "<channel|>"];
                    if let Some((pos, tag_len)) = find_earliest_tag(&self.buf, THINK_CLOSE_TAGS) {
                        if pos > 0 {
                            let head = self.buf[..pos].to_string();
                            push_reasoning(events, &head);
                        }
                        self.buf.drain(..pos + tag_len);
                        self.mode = ParserMode::Content;
                        self.after_block_ws = true;
                        self.emitted_content_since_block = false;
                        continue;
                    }
                    let keep = longest_tag_prefix_suffix(&self.buf, THINK_CLOSE_TAGS);
                    let safe_end = self.buf.len().saturating_sub(keep);
                    if safe_end > 0 {
                        let emit = self.buf[..safe_end].to_string();
                        self.buf.drain(..safe_end);
                        push_reasoning(events, &emit);
                    }
                    break;
                }

                ParserMode::Content => {
                    const CONTENT_TAGS: &[(&str, ParserMode, bool)] = &[
                        ("<tool_call>", ParserMode::ToolCall, false),
                        ("<think>", ParserMode::Thinking, false),
                        ("<|channel>thought", ParserMode::Thinking, true),
                    ];
                    let tag_names: Vec<&str> = CONTENT_TAGS.iter().map(|t| t.0).collect();
                    if let Some((pos, tag_len)) = find_earliest_tag(&self.buf, &tag_names) {
                        if pos > 0 {
                            let head = self.buf[..pos].to_string();
                            self.emit_content_text(events, &head);
                        }
                        let matched_tag = &self.buf[pos..pos + tag_len];
                        let (_, next_mode, strip_nl) = CONTENT_TAGS
                            .iter()
                            .find(|(t, _, _)| *t == matched_tag)
                            .copied()
                            .unwrap();
                        self.buf.drain(..pos + tag_len);
                        self.mode = next_mode;
                        self.expect_optional_newline = strip_nl;
                        continue;
                    }

                    let keep = longest_tag_prefix_suffix(&self.buf, &tag_names);
                    let safe_end = self.buf.len().saturating_sub(keep);
                    if safe_end > 0 {
                        let emit = self.buf[..safe_end].to_string();
                        self.buf.drain(..safe_end);
                        self.emit_content_text(events, &emit);
                    }
                    break;
                }

                ParserMode::ToolCall => {
                    const TOOL_CLOSE_TAG: &str = "</tool_call>";
                    if let Some(pos) = self.buf.find(TOOL_CLOSE_TAG) {
                        let body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + TOOL_CLOSE_TAG.len());
                        self.mode = ParserMode::Content;
                        self.after_block_ws = true;
                        self.emitted_content_since_block = false;

                        if let Some(tc) = self.try_parse_tool_call(&body) {
                            events.push(ParsedEvent::ToolCall(tc));
                        } else {
                            let raw = format!("<tool_call>{body}</tool_call>");
                            push_content(events, &raw);
                            self.emitted_content_since_block = true;
                        }
                        continue;
                    }
                    break;
                }
            }
        }
    }

    fn emit_content_text(&mut self, events: &mut Vec<ParsedEvent>, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.after_block_ws && !self.emitted_content_since_block {
            if let Some(non_ws_idx) = text.find(|c: char| !c.is_whitespace()) {
                self.after_block_ws = false;
                self.emitted_content_since_block = true;
                push_content(events, &text[non_ws_idx..]);
            }
            return;
        }
        self.emitted_content_since_block = true;
        push_content(events, text);
    }

    fn try_parse_tool_call(&mut self, body: &str) -> Option<ParsedToolCall> {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            return None;
        }

        // Format 1: JSON object inside <tool_call>...</tool_call>
        if trimmed.starts_with('{') {
            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                let name = val.get("name")?.as_str()?.trim().to_string();
                let args_val = val.get("arguments").cloned().unwrap_or_else(|| Value::Object(Default::default()));
                let arguments_json = match args_val {
                    Value::String(s) => s,
                    other => serde_json::to_string(&other).ok()?,
                };
                return Some(ParsedToolCall {
                    id: next_tool_call_id(),
                    name,
                    arguments_json,
                });
            }
        }

        // Format 2: Qwen4 / Qwen3.5 XML `<function=NAME><parameter=K>V</parameter></function>`
        if let Some(fn_pos) = trimmed.find("<function=") {
            let after_eq = &trimmed[fn_pos + "<function=".len()..];
            let name_end = after_eq.find('>')?;
            let fn_name = after_eq[..name_end].trim().to_string();
            if fn_name.is_empty() {
                return None;
            }
            let fn_body_start = &after_eq[name_end + 1..];
            let fn_body = fn_body_start
                .find("</function>")
                .map(|end| &fn_body_start[..end])
                .unwrap_or(fn_body_start);

            let schema = self.tool_schemas.get(&fn_name);
            let mut args_obj = serde_json::Map::new();
            let mut rest = fn_body;
            while let Some(param_pos) = rest.find("<parameter=") {
                let after_param = &rest[param_pos + "<parameter=".len()..];
                let Some(k_end) = after_param.find('>') else {
                    break;
                };
                let key = after_param[..k_end].trim().to_string();
                let val_region = &after_param[k_end + 1..];
                let (raw_val, next_rest) = if let Some(v_end) = val_region.find("</parameter>") {
                    (&val_region[..v_end], &val_region[v_end + "</parameter>".len()..])
                } else {
                    (val_region, "")
                };
                let clean_val = strip_single_edge_newline(raw_val);
                let parsed_val = coerce_param_value(clean_val, schema, &key);
                args_obj.insert(key, parsed_val);
                rest = next_rest;
            }

            let arguments_json = serde_json::to_string(&Value::Object(args_obj)).ok()?;
            return Some(ParsedToolCall {
                id: next_tool_call_id(),
                name: fn_name,
                arguments_json,
            });
        }

        None
    }
}

fn push_reasoning(events: &mut Vec<ParsedEvent>, s: &str) {
    if s.is_empty() {
        return;
    }
    if let Some(ParsedEvent::ReasoningDelta(prev)) = events.last_mut() {
        prev.push_str(s);
    } else {
        events.push(ParsedEvent::ReasoningDelta(s.to_string()));
    }
}

fn push_content(events: &mut Vec<ParsedEvent>, s: &str) {
    if s.is_empty() {
        return;
    }
    if let Some(ParsedEvent::ContentDelta(prev)) = events.last_mut() {
        prev.push_str(s);
    } else {
        events.push(ParsedEvent::ContentDelta(s.to_string()));
    }
}

fn find_earliest_tag(haystack: &str, tags: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for tag in tags {
        if let Some(pos) = haystack.find(tag) {
            let replace = match best {
                Some((best_pos, _)) => pos < best_pos,
                None => true,
            };
            if replace {
                best = Some((pos, tag.len()));
            }
        }
    }
    best
}

fn longest_tag_prefix_suffix(haystack: &str, tags: &[&str]) -> usize {
    let max_tag_len = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    let max_check = haystack.len().min(max_tag_len.saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = haystack.len() - len;
        if !haystack.is_char_boundary(start) {
            continue;
        }
        let suffix = &haystack[start..];
        if tags.iter().any(|t| t.starts_with(suffix)) {
            return len;
        }
    }
    0
}

fn strip_single_edge_newline(raw: &str) -> &str {
    let mut s = raw;
    if let Some(rest) = s.strip_prefix("\r\n") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix('\n') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix("\r\n") {
        s = rest;
    } else if let Some(rest) = s.strip_suffix('\n') {
        s = rest;
    }
    s
}

fn schema_param_type<'a>(schema: Option<&'a Value>, param_name: &str) -> Option<&'a str> {
    let props = schema?.get("properties")?.as_object()?;
    let prop = props.get(param_name)?;
    prop.get("type").and_then(|v| v.as_str())
}

fn coerce_param_value(raw: &str, schema: Option<&Value>, param_name: &str) -> Value {
    match schema_param_type(schema, param_name) {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") => {
            if let Ok(n) = raw.trim().parse::<i64>() {
                Value::Number(n.into())
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if let Ok(f) = raw.trim().parse::<f64>() {
                if let Some(num) = serde_json::Number::from_f64(f) {
                    return Value::Number(num);
                }
            }
            Value::String(raw.to_string())
        }
        Some("boolean") => match raw.trim() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("array") | Some("object") => {
            serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            let t = raw.trim();
            if t == "true" {
                Value::Bool(true)
            } else if t == "false" {
                Value::Bool(false)
            } else if t == "null" {
                Value::Null
            } else if let Ok(n) = t.parse::<i64>() {
                // Preserve leading-zero strings like "01234" when no integer schema is present.
                if t == "0" || (!t.starts_with('0') && !t.starts_with("-0")) {
                    Value::Number(n.into())
                } else {
                    Value::String(raw.to_string())
                }
            } else if (t.starts_with('{') && t.ends_with('}'))
                || (t.starts_with('[') && t.ends_with(']'))
            {
                serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn stop_buffer_handles_cross_chunk_stops() {
        let mut sb = StopBuffer::new(vec!["\nUser:".to_string(), "<|end|>".to_string()]);
        assert_eq!(sb.push("hello"), ("hello".to_string(), None));
        assert_eq!(sb.push("\nUs"), (String::new(), None));
        assert_eq!(
            sb.push("er: next"),
            (String::new(), Some("\nUser:".to_string()))
        );
        assert_eq!(sb.finish(), "");

        let mut sb2 = StopBuffer::new(vec!["STOP".to_string()]);
        assert_eq!(sb2.push("abcST"), ("abc".to_string(), None));
        assert_eq!(sb2.push("XYZ"), ("STXYZ".to_string(), None));
        assert_eq!(sb2.finish(), "");
    }

    #[test]
    fn parses_qwen4_initial_thinking_and_xml_tool_call() {
        let mut schemas = HashMap::new();
        schemas.insert(
            "get_weather".to_string(),
            json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                    "metric": { "type": "boolean" }
                }
            }),
        );
        let mut parser = AssistantOutputParser::new(true, schemas);
        let chunks = [
            "Need to check ",
            "weather.</th",
            "ink>\n\n",
            "<tool_",
            "call>\n<function=get_weather>\n",
            "<parameter=city>San Francisco</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "<parameter=metric>true</parameter>\n",
            "</function>\n</tool_ca",
            "ll>",
        ];

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in chunks {
            for ev in parser.push(ch) {
                match ev {
                    ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                    ParsedEvent::ContentDelta(s) => content.push_str(&s),
                    ParsedEvent::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                ParsedEvent::ContentDelta(s) => content.push_str(&s),
                ParsedEvent::ToolCall(tc) => calls.push(tc),
            }
        }

        assert_eq!(reasoning, "Need to check weather.");
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let parsed_args: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(parsed_args["city"], json!("San Francisco"));
        assert_eq!(parsed_args["days"], json!(3));
        assert_eq!(parsed_args["metric"], json!(true));
    }

    #[test]
    fn parses_gemma4_thought_channel_and_content() {
        let mut parser = AssistantOutputParser::new(false, HashMap::new());
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in ["<|chan", "nel>thought\n2+2 is 4", "<chan", "nel|>\n\n4"] {
            for ev in parser.push(ch) {
                match ev {
                    ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                    ParsedEvent::ContentDelta(s) => content.push_str(&s),
                    ParsedEvent::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                ParsedEvent::ContentDelta(s) => content.push_str(&s),
                ParsedEvent::ToolCall(_) => {}
            }
        }
        assert_eq!(reasoning, "2+2 is 4");
        assert_eq!(content, "4");
    }

    #[test]
    fn parses_json_tool_call_and_preserves_zip_strings() {
        let mut schemas = HashMap::new();
        schemas.insert(
            "lookup".to_string(),
            json!({
                "type": "object",
                "properties": {
                    "zip": { "type": "string" }
                }
            }),
        );
        let mut parser = AssistantOutputParser::new(false, schemas);
        let evs = parser.push(
            "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"zip\": \"02139\"}}\n</tool_call>",
        );
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            ParsedEvent::ToolCall(tc) => {
                assert_eq!(tc.name, "lookup");
                let v: Value = serde_json::from_str(&tc.arguments_json).unwrap();
                assert_eq!(v["zip"], json!("02139"));
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[test]
    fn skips_leading_whitespace_before_tool_call_when_not_thinking() {
        let mut parser = AssistantOutputParser::new(false, HashMap::new());
        let mut evs = parser.push("\n\n<tool_call>\n<function=ping>\n</function>\n</tool_call>");
        evs.extend(parser.finish());
        assert_eq!(evs.len(), 1);
        assert!(matches!(&evs[0], ParsedEvent::ToolCall(tc) if tc.name == "ping"));
    }
}
