use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Model,
    Tool,
}

impl ChatRole {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" => Self::System,
            "developer" => Self::Developer,
            "assistant" => Self::Assistant,
            "model" => Self::Model,
            "tool" => Self::Tool,
            _ => Self::User,
        }
    }

    pub fn gemma_turn_name(self) -> &'static str {
        match self {
            Self::System | Self::Developer => "system",
            Self::User => "user",
            Self::Assistant | Self::Model => "model",
            Self::Tool => "tool",
        }
    }

    pub fn qwen4_turn_name(self) -> &'static str {
        match self {
            Self::System | Self::Developer => "system",
            Self::User => "user",
            Self::Assistant | Self::Model => "assistant",
            Self::Tool => "tool",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ChatFormatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    /// When true, prepends literal `<bos>` string. Default is `false` because
    /// `Tokenizer::encode(..., add_bos=true)` prepends `bos_token_id` directly.
    pub include_bos_token: bool,
}

impl Default for ChatFormatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: false,
            include_bos_token: false,
        }
    }
}

/// Strips `<|channel>...<channel|>` reasoning blocks from assistant history turns,
/// matching the canonical Google Gemma 4 `strip_thinking` Jinja macro.
pub fn strip_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") {
            result.push_str(before);
        } else {
            result.push_str(part);
        }
    }
    result.trim().to_string()
}

/// Formats chat turns using the canonical Google Gemma 4 chat template (`<|turn>role\n...<turn|>\n`).
pub fn format_gemma4_chat(messages: &[ChatMessage], opts: ChatFormatOptions) -> String {
    let mut out = String::new();
    if opts.include_bos_token {
        out.push_str("<bos>");
    }

    let mut start_idx = 0usize;
    let first_is_system = messages
        .first()
        .is_some_and(|m| matches!(m.role, ChatRole::System | ChatRole::Developer));

    if opts.enable_thinking || first_is_system {
        out.push_str("<|turn>system\n");
        if opts.enable_thinking {
            out.push_str("<|think|>\n");
        }
        if first_is_system {
            out.push_str(messages[0].content.trim());
            start_idx = 1;
        }
        out.push_str("<turn|>\n");
    }

    let mut prev_non_tool_role: Option<ChatRole> = None;
    let loop_slice = &messages[start_idx..];

    for (idx, msg) in loop_slice.iter().enumerate() {
        if msg.role == ChatRole::Tool {
            continue;
        }
        let role_name = msg.role.gemma_turn_name();
        let continue_same_model_turn = role_name == "model"
            && prev_non_tool_role.is_some_and(|r| matches!(r, ChatRole::Assistant | ChatRole::Model));

        if !continue_same_model_turn {
            out.push_str("<|turn>");
            out.push_str(role_name);
            out.push('\n');
        }

        if role_name == "model" {
            out.push_str(&strip_thinking(&msg.content));
        } else {
            out.push_str(msg.content.trim());
        }

        let next_non_tool = loop_slice[idx + 1..]
            .iter()
            .find(|m| m.role != ChatRole::Tool);
        let continues_into_next = role_name == "model"
            && next_non_tool.is_some_and(|m| matches!(m.role, ChatRole::Assistant | ChatRole::Model));

        if !continues_into_next {
            out.push_str("<turn|>\n");
        }
        prev_non_tool_role = Some(msg.role);
    }

    if opts.add_generation_prompt {
        out.push_str("<|turn>model\n");
        if !opts.enable_thinking {
            out.push_str("<|channel>thought\n<channel|>");
        }
    }

    out
}

/// Strips `<think>...</think>` reasoning blocks from Qwen4 assistant turns.
pub fn strip_qwen4_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("</think>") {
        if let Some((before, _)) = part.split_once("<think>") {
            result.push_str(before);
        } else {
            result.push_str(part);
        }
    }
    result.trim().to_string()
}

/// Formats chat turns using the Qwen4 ChatML template (`<|im_start|>role\n...<|im_end|>\n`)
/// with `<think>` generation prompt control.
pub fn format_qwen4_chat(messages: &[ChatMessage], enable_thinking: bool) -> String {
    format_qwen4_chat_with_options(
        messages,
        ChatFormatOptions {
            add_generation_prompt: true,
            enable_thinking,
            include_bos_token: false,
        },
    )
}

/// Formats chat turns using the Qwen4 ChatML template with explicit `ChatFormatOptions`.
pub fn format_qwen4_chat_with_options(
    messages: &[ChatMessage],
    opts: ChatFormatOptions,
) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(msg.role.qwen4_turn_name());
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }

    if opts.add_generation_prompt {
        if opts.enable_thinking {
            out.push_str("<|im_start|>assistant\n<think>");
        } else {
            out.push_str("<|im_start|>assistant\n<think></think>");
        }
    }

    out
}

/// Reasoning effort level controlling Qwen4 `<think>` and Gemma 4 thinking prompts.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    #[default]
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" | "high" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }
}

/// Serialized OpenAI tool invocation carried on an assistant message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(default)]
    pub id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

/// OpenAI tool definition serialized into model tool prompt instructions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatToolDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

/// OpenAI/Anthropic chat turn carrying optional reasoning text and tool call metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RichChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ChatToolCall>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl RichChatMessage {
    pub fn simple(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

/// Formatting options for OpenAI/Anthropic requests with tools, reasoning effort, and response format.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenAiChatFormatOptions {
    pub add_generation_prompt: bool,
    pub reasoning_effort: ReasoningEffort,
    pub preserve_thinking: bool,
    pub tools: Vec<ChatToolDef>,
    pub tool_choice_instruction: Option<String>,
    pub json_instruction: Option<String>,
}

impl Default for OpenAiChatFormatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            reasoning_effort: ReasoningEffort::Off,
            preserve_thinking: true,
            tools: Vec::new(),
            tool_choice_instruction: None,
            json_instruction: None,
        }
    }
}

fn render_qwen4_tools_block(tools: &[ChatToolDef]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let mut func = serde_json::Map::new();
        func.insert("name".to_string(), serde_json::Value::String(tool.name.clone()));
        if let Some(desc) = &tool.description {
            func.insert("description".to_string(), serde_json::Value::String(desc.clone()));
        }
        if let Some(params) = &tool.parameters {
            func.insert("parameters".to_string(), params.clone());
        }
        if let Some(strict) = tool.strict {
            func.insert("strict".to_string(), serde_json::Value::Bool(strict));
        }
        let wrapper = serde_json::json!({
            "type": "function",
            "function": func,
        });
        out.push_str(&wrapper.to_string());
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n</tool_call>",
    );
    out
}

fn render_qwen4_tool_calls(tool_calls: &[ChatToolCall]) -> String {
    let mut out = String::new();
    for tc in tool_calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&tc.name);
        out.push_str(">\n");
        let parsed = serde_json::from_str::<serde_json::Value>(&tc.arguments);
        match parsed {
            Ok(serde_json::Value::Object(map)) => {
                for (k, v) in map {
                    out.push_str("<parameter=");
                    out.push_str(&k);
                    out.push_str(">\n");
                    match v {
                        serde_json::Value::String(s) => out.push_str(&s),
                        other => out.push_str(&other.to_string()),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            _ => {
                let raw = tc.arguments.trim();
                if !raw.is_empty() {
                    out.push_str("<parameter=arguments>\n");
                    out.push_str(raw);
                    out.push_str("\n</parameter>\n");
                }
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn flush_pending_tool_msgs<'a>(
    ordered: &mut Vec<&'a RichChatMessage>,
    pending: &mut Vec<(Option<usize>, &'a RichChatMessage)>,
    unresolved: &mut bool,
) {
    if pending.is_empty() {
        return;
    }
    if !*unresolved {
        pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
    }
    for (_, msg) in pending.drain(..) {
        ordered.push(msg);
    }
    *unresolved = false;
}

fn reorder_tool_messages(messages: &[RichChatMessage]) -> Vec<&RichChatMessage> {
    let mut ordered: Vec<&RichChatMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, &RichChatMessage)> = Vec::new();
    let mut unresolved = false;

    for msg in messages {
        if msg.role != ChatRole::Tool {
            flush_pending_tool_msgs(&mut ordered, &mut pending, &mut unresolved);
            if matches!(msg.role, ChatRole::Assistant | ChatRole::Model) {
                call_ids.clear();
                for tc in &msg.tool_calls {
                    if let Some(id) = &tc.id {
                        call_ids.push(id.clone());
                    }
                }
            }
            ordered.push(msg);
        } else {
            let pos = msg
                .tool_call_id
                .as_ref()
                .and_then(|cid| call_ids.iter().position(|id| id == cid));
            if pos.is_none() {
                unresolved = true;
            }
            pending.push((pos, msg));
        }
    }
    flush_pending_tool_msgs(&mut ordered, &mut pending, &mut unresolved);
    ordered
}

/// Formats OpenAI/Anthropic messages using Qwen4's canonical Jinja chat template semantics.
pub fn format_qwen4_openai_chat(
    messages: &[RichChatMessage],
    opts: &OpenAiChatFormatOptions,
) -> String {
    let mut out = String::new();
    out.push_str("<|im_start|>system\nReasoning effort is set to ");
    out.push_str(opts.reasoning_effort.as_str());
    out.push('.');
    if !opts.tools.is_empty() {
        out.push_str("\n\n");
        out.push_str(&render_qwen4_tools_block(&opts.tools));
    }
    if let Some(instr) = opts
        .tool_choice_instruction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push_str("\n\n");
        out.push_str(instr);
    }
    if let Some(instr) = opts
        .json_instruction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push_str("\n\n");
        out.push_str(instr);
    }
    out.push_str("<|im_end|>\n");

    let ordered = reorder_tool_messages(messages);
    let last_user_idx = ordered
        .iter()
        .rposition(|m| matches!(m.role, ChatRole::User));

    for (idx, msg) in ordered.iter().enumerate() {
        match msg.role {
            ChatRole::System | ChatRole::Developer => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            ChatRole::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            ChatRole::Assistant | ChatRole::Model => {
                let keep_reasoning =
                    opts.preserve_thinking || last_user_idx.is_none_or(|u| idx >= u);
                let reasoning = if keep_reasoning {
                    msg.reasoning_content.as_deref().unwrap_or("").trim()
                } else {
                    ""
                };
                let content = msg.content.trim();
                out.push_str("<|im_start|>assistant\n<think>");
                if opts.reasoning_effort == ReasoningEffort::Off && reasoning.is_empty() {
                    out.push_str("</think>");
                } else {
                    out.push_str(reasoning);
                    out.push_str("</think>");
                }
                out.push_str(content);
                if !msg.tool_calls.is_empty() {
                    out.push_str(&render_qwen4_tool_calls(&msg.tool_calls));
                }
                out.push_str("<|im_end|>\n");
            }
            ChatRole::Tool => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&msg.content);
                out.push_str("\n<|im_end|>\n");
            }
        }
    }

    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if opts.reasoning_effort == ReasoningEffort::Off {
            out.push_str("</think>");
        }
    }

    out
}

/// Formats OpenAI/Anthropic messages for Gemma 4 including optional tools and thinking prompts.
pub fn format_gemma4_openai_chat(
    messages: &[RichChatMessage],
    opts: &OpenAiChatFormatOptions,
) -> String {
    let mut base_msgs: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
    let mut sys_parts: Vec<String> = Vec::new();
    let mut start_idx = 0usize;
    if let Some(first) = messages.first() {
        if matches!(first.role, ChatRole::System | ChatRole::Developer) {
            let trimmed = first.content.trim();
            if !trimmed.is_empty() {
                sys_parts.push(trimmed.to_string());
            }
            start_idx = 1;
        }
    }
    if !opts.tools.is_empty() {
        sys_parts.push(render_qwen4_tools_block(&opts.tools));
    }
    if let Some(instr) = opts
        .tool_choice_instruction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sys_parts.push(instr.to_string());
    }
    if let Some(instr) = opts
        .json_instruction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sys_parts.push(instr.to_string());
    }
    if !sys_parts.is_empty() {
        base_msgs.push(ChatMessage::system(sys_parts.join("\n\n")));
    }

    for msg in &messages[start_idx..] {
        match msg.role {
            ChatRole::Tool => {
                let mut body = String::from("<tool_response>\n");
                if let Some(name) = &msg.name {
                    body.push_str(&format!("<name>{name}</name>\n"));
                }
                body.push_str(msg.content.trim());
                body.push_str("\n</tool_response>");
                base_msgs.push(ChatMessage::user(body));
            }
            ChatRole::Assistant | ChatRole::Model => {
                let mut body = msg.content.trim().to_string();
                if !msg.tool_calls.is_empty() {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(&render_qwen4_tool_calls(&msg.tool_calls));
                }
                base_msgs.push(ChatMessage::new(msg.role, body));
            }
            _ => base_msgs.push(ChatMessage::new(msg.role, msg.content.clone())),
        }
    }

    format_gemma4_chat(
        &base_msgs,
        ChatFormatOptions {
            add_generation_prompt: opts.add_generation_prompt,
            enable_thinking: opts.reasoning_effort.is_enabled(),
            include_bos_token: false,
        },
    )
}

/// Reasoning effort the Inkling 2 template uses when the caller does not give one.
pub const INKLING2_DEFAULT_REASONING_EFFORT: f32 = 0.9;
/// Largest effort the Inkling 2 template accepts.
pub const INKLING2_MAX_REASONING_EFFORT: f32 = 0.99;

const INKLING2_END_MESSAGE: &str = "<|end_message|>";
const INKLING2_END_SAMPLING: &str = "<|content_model_end_sampling|>";
const INKLING2_MODEL_HEADER: &str = "<|message_model|>";
const INKLING2_CONTENT_THINKING: &str = "<|content_thinking|>";
const INKLING2_CONTENT_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// Block kinds whose body counts as visible assistant content.
const INKLING2_CONTENT_KINDS: [&str; 3] = [
    "<|content_text|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_text|>",
];

impl ChatRole {
    pub fn inkling2_role_token(self) -> &'static str {
        match self {
            Self::System | Self::Developer => "<|message_system|>",
            Self::User => "<|message_user|>",
            Self::Assistant | Self::Model => INKLING2_MODEL_HEADER,
            Self::Tool => "<|message_tool|>",
        }
    }
}

/// Maps the template's named effort levels to their numeric value.
pub fn inkling2_effort_from_name(name: &str) -> Option<f32> {
    match name.trim() {
        "none" => Some(0.0),
        "minimal" => Some(0.1),
        "low" => Some(0.2),
        "medium" => Some(0.7),
        "high" => Some(0.9),
        "xhigh" | "max" => Some(0.99),
        _ => None,
    }
}

fn push_inkling2_effort(out: &mut String, effort: f32) {
    let effort = if effort.is_finite() {
        effort.clamp(0.0, INKLING2_MAX_REASONING_EFFORT)
    } else {
        INKLING2_DEFAULT_REASONING_EFFORT
    };
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if effort == 0.0 {
        out.push('0');
    } else {
        out.push_str(&effort.to_string());
    }
    out.push_str(INKLING2_END_MESSAGE);
}

/// Formats chat turns with the Inkling 2 template (`chat_template.jinja` of
/// `thinkingmachines/Inkling-2-Mini`, which the ggml-org and unsloth GGUFs embed unchanged).
///
/// Every turn is `<role token><|content_text|>text<|end_message|>` and assistant turns also
/// end with `<|content_model_end_sampling|>`. A system line `Thinking effort level: N` goes
/// in front of the first non-system message, or at the end when there is none.
///
/// The template has no generation prompt. The model writes its own `<|message_model|>`
/// header, so `add_generation_prompt` changes nothing. `include_bos_token` is also ignored
/// because the model has no BOS token. `enable_thinking = true` gives the template default
/// effort of 0.9 and `false` gives 0, the template's `none` level. Use
/// [`format_inkling2_chat_with_effort`] for any other level.
pub fn format_inkling2_chat(messages: &[ChatMessage], opts: ChatFormatOptions) -> String {
    let effort = if opts.enable_thinking {
        INKLING2_DEFAULT_REASONING_EFFORT
    } else {
        0.0
    };
    format_inkling2_chat_with_effort(messages, effort)
}

/// Inkling 2 chat formatting with an explicit reasoning effort in `0.0..=0.99`. Values outside
/// that range are clamped (the Jinja template raises an error for them).
pub fn format_inkling2_chat_with_effort(messages: &[ChatMessage], effort: f32) -> String {
    let mut out = String::new();
    let mut effort_emitted = false;
    for msg in messages {
        let is_system = matches!(msg.role, ChatRole::System | ChatRole::Developer);
        if !effort_emitted && !is_system {
            push_inkling2_effort(&mut out, effort);
            effort_emitted = true;
        }
        let is_assistant = matches!(msg.role, ChatRole::Assistant | ChatRole::Model);
        out.push_str(msg.role.inkling2_role_token());
        out.push_str("<|content_text|>");
        if is_assistant {
            out.push_str(&strip_inkling2_thinking(&msg.content));
        } else {
            out.push_str(&msg.content);
        }
        out.push_str(INKLING2_END_MESSAGE);
        if is_assistant {
            out.push_str(INKLING2_END_SAMPLING);
        }
    }
    if !effort_emitted {
        push_inkling2_effort(&mut out, effort);
    }
    out
}

/// Splits raw Inkling 2 assistant output into `(reasoning, content)`.
///
/// The model writes a list of blocks, each `<|message_model|>NAME?<|content_KIND|>body<|end_message|>`,
/// and ends with `<|content_model_end_sampling|>`. Thinking bodies go to `reasoning`. Text,
/// tool error and tool text bodies go to `content`. Tool call JSON blocks are dropped. Bodies
/// are joined without a separator and are not trimmed, like the `response_template` in
/// `tokenizer_config.json`. A block cut off by the token limit keeps what it has. Text with
/// no block markers (decoded without special tokens) comes back unchanged as content.
pub fn split_inkling2_response(raw: &str) -> (String, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut rest = raw;
    loop {
        let mut next: Option<(usize, &str)> = None;
        for marker in INKLING2_CONTENT_KINDS
            .iter()
            .copied()
            .chain([INKLING2_CONTENT_THINKING, INKLING2_CONTENT_TOOL_JSON])
        {
            if let Some(pos) = rest.find(marker) {
                if next.is_none_or(|(best, _)| pos < best) {
                    next = Some((pos, marker));
                }
            }
        }
        let Some((pos, marker)) = next else {
            push_inkling2_outside_text(&mut content, rest);
            break;
        };
        push_inkling2_outside_text(&mut content, &rest[..pos]);
        let after = &rest[pos + marker.len()..];
        let (body, tail) = match (after.find(INKLING2_END_MESSAGE), after.find(INKLING2_END_SAMPLING)) {
            (Some(e), Some(s)) if s < e => (&after[..s], &after[s..]),
            (Some(e), _) => (&after[..e], &after[e + INKLING2_END_MESSAGE.len()..]),
            (None, Some(s)) => (&after[..s], &after[s..]),
            (None, None) => (after, ""),
        };
        if marker == INKLING2_CONTENT_THINKING {
            reasoning.push_str(body);
        } else if marker != INKLING2_CONTENT_TOOL_JSON {
            content.push_str(body);
        }
        rest = tail;
    }
    (reasoning, content)
}

/// Text between blocks is only block headers and end markers. Anything else is kept.
fn push_inkling2_outside_text(content: &mut String, outside: &str) {
    let visible = match outside.find(INKLING2_MODEL_HEADER) {
        Some(pos) => &outside[..pos],
        None => outside,
    };
    for part in visible.split(INKLING2_END_SAMPLING) {
        for piece in part.split(INKLING2_END_MESSAGE) {
            content.push_str(piece);
        }
    }
}

/// Removes thinking blocks and block markers from raw Inkling 2 assistant output and returns
/// the visible content. See [`split_inkling2_response`].
pub fn strip_inkling2_thinking(text: &str) -> String {
    split_inkling2_response(text).1
}

/// Reasoning strength the Muse Glimmer template writes when the caller gives none (`xhigh`).
pub const GLIMMER_DEFAULT_REASONING_STRENGTH: u32 = 512;

const GLIMMER_SYSTEM_INTRO: &str =
    "You are an open source large language model trained by Meta Superintelligence Labs";
const GLIMMER_KNOWLEDGE_CUTOFF: &str = "2026-02-28";
const GLIMMER_RECIPIENTS: &str = "Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\
\n# Valid recipients: \"self\", \"commentary\", \"user\".";

/// Reasoning strength of a Muse Glimmer effort name (`low`, `medium`, `high`, `xhigh`).
pub fn glimmer_reasoning_strength(name: &str) -> Option<u32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "low" => Some(8),
        "medium" => Some(32),
        "high" => Some(256),
        "xhigh" => Some(512),
        _ => None,
    }
}

/// The template's `esc` macro: breaks `<|` and the media placeholders so caller text cannot
/// be tokenized as structure.
fn glimmer_esc(text: &str) -> String {
    text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

/// Muse Glimmer chat formatting with the template defaults: reasoning strength 512 and no
/// current-date line (the Jinja template adds one from the wall clock). `enable_thinking` is
/// ignored: the model always starts with a `to=self` message, the strength only bounds it.
pub fn format_glimmer_chat(messages: &[ChatMessage], opts: ChatFormatOptions) -> String {
    format_glimmer_chat_with(messages, opts, GLIMMER_DEFAULT_REASONING_STRENGTH, None)
}

/// Muse Glimmer chat formatting (the text-only path of the GGUF's Jinja template, no tools).
///
/// The system block always exists: an intro line, the knowledge cutoff, `current_date` when
/// given, the first message if it is a system or developer message, the reasoning strength
/// (unless those instructions already state one) and the recipient list. The generation
/// prompt is `<|start|>assistant`; the model continues with ` to=self<|message|>...`.
/// Assistant history is rendered as its user-visible content only.
pub fn format_glimmer_chat_with(
    messages: &[ChatMessage],
    opts: ChatFormatOptions,
    reasoning_strength: u32,
    current_date: Option<&str>,
) -> String {
    let mut out = String::new();
    if opts.include_bos_token {
        out.push_str("<|begin_of_text|>");
    }
    let (instructions, rest) = match messages.first() {
        Some(m) if matches!(m.role, ChatRole::System | ChatRole::Developer) => {
            let text = glimmer_esc(&m.content)
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (text, &messages[1..])
        }
        _ => (String::new(), messages),
    };
    let mut parts = vec![
        GLIMMER_SYSTEM_INTRO.to_string(),
        format!("Knowledge cutoff: {GLIMMER_KNOWLEDGE_CUTOFF}."),
    ];
    if let Some(date) = current_date.filter(|d| !d.is_empty()) {
        parts.push(format!("Current date: {date}."));
    }
    let has_strength = instructions.to_lowercase().contains("reasoning strength:");
    if !instructions.is_empty() {
        parts.push(instructions);
    }
    if !has_strength {
        parts.push(format!("Reasoning strength: {reasoning_strength}."));
    }
    parts.push(GLIMMER_RECIPIENTS.to_string());
    out.push_str("<|start|>system<|message|>");
    out.push_str(&parts.join("\n\n"));
    out.push_str("<|eot|>");

    for msg in rest {
        match msg.role {
            ChatRole::System => {
                out.push_str("<|start|>system<|message|>");
                out.push_str(&glimmer_esc(&msg.content));
            }
            ChatRole::Developer => {
                out.push_str("<|start|>developer<|message|>");
                out.push_str(&glimmer_esc(&msg.content));
            }
            ChatRole::User => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&glimmer_esc(&msg.content));
            }
            ChatRole::Tool => {
                out.push_str("<|start|>tool tool<|message|><tool_output name=\"tool\">\n");
                out.push_str(&glimmer_esc(&msg.content));
                out.push_str("\n</tool_output>");
            }
            ChatRole::Assistant | ChatRole::Model => {
                out.push_str("<|start|>assistant to=user<|message|>");
                out.push_str(&glimmer_esc(&split_glimmer_response(&msg.content).1));
            }
        }
        out.push_str("<|eot|>");
    }
    if opts.add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}

/// Splits raw Muse Glimmer assistant output into `(reasoning, content)`.
///
/// After the generation prompt the model writes messages of the form
/// ` to=RECIPIENT<|message|>body<|eom|>`, each new one opened by `<|start|>assistant`, and ends
/// the turn with `<|eot|>`. Bodies addressed to `self` are reasoning; `user` and `commentary`
/// bodies are content. Text without a `<|message|>` marker comes back unchanged as content.
pub fn split_glimmer_response(raw: &str) -> (String, String) {
    if !raw.contains("<|message|>") {
        return (String::new(), raw.to_string());
    }
    let mut reasoning = String::new();
    let mut content = String::new();
    for segment in raw.split("<|start|>") {
        let Some((header, body)) = segment.split_once("<|message|>") else {
            continue;
        };
        let body = body.split("<|eom|>").next().unwrap_or("");
        let body = body.split("<|eot|>").next().unwrap_or("");
        let recipient = header
            .split_whitespace()
            .find_map(|w| w.strip_prefix("to="))
            .unwrap_or("user");
        match recipient {
            "self" => reasoning.push_str(body),
            "user" | "commentary" => content.push_str(body),
            _ => {}
        }
    }
    (reasoning, content)
}

#[cfg(test)]
mod glimmer_template_tests {
    use super::*;

    #[test]
    fn default_prompt_matches_the_jinja_template() {
        let got = format_glimmer_chat(&[ChatMessage::user("Hi <|eot|> there")], ChatFormatOptions::default());
        let want = "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n\
Knowledge cutoff: 2026-02-28.\n\n\
Reasoning strength: 512.\n\n\
Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>\
<|start|>user<|message|>Hi < |eot|> there<|eot|><|start|>assistant";
        assert_eq!(got, want);
    }

    #[test]
    fn system_message_date_strength_and_history() {
        let msgs = [
            ChatMessage::system("Be brief. Reasoning effort: 8."),
            ChatMessage::user("2+2?"),
            ChatMessage::assistant(" to=self<|message|>easy<|eom|><|start|>assistant to=user<|message|>4<|eot|>"),
            ChatMessage::user("And 3+3?"),
        ];
        let opts = ChatFormatOptions { include_bos_token: true, ..ChatFormatOptions::default() };
        let got = format_glimmer_chat_with(&msgs, opts, glimmer_reasoning_strength("low").unwrap(), Some("2026-12-18"));
        assert!(got.starts_with("<|begin_of_text|><|start|>system<|message|>You are"));
        assert!(got.contains("Knowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-18.\n\nBe brief. Reasoning strength: 8.\n\nUse the appropriate"));
        // The instructions already state a strength, so the template adds none.
        assert_eq!(got.matches("Reasoning strength:").count(), 1);
        assert!(got.ends_with(
            "<|eot|><|start|>user<|message|>2+2?<|eot|><|start|>assistant to=user<|message|>4<|eot|>\
<|start|>user<|message|>And 3+3?<|eot|><|start|>assistant"
        ));
        let no_gen = format_glimmer_chat(&msgs[..2], ChatFormatOptions { add_generation_prompt: false, ..ChatFormatOptions::default() });
        assert!(no_gen.ends_with("<|start|>user<|message|>2+2?<|eot|>"));
        assert_eq!(glimmer_reasoning_strength("XHigh"), Some(512));
        assert_eq!(glimmer_reasoning_strength("none"), None);
    }

    #[test]
    fn response_split() {
        let raw = " to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>working. <|eom|><|start|>assistant to=user<|message|>done<|eot|>";
        assert_eq!(split_glimmer_response(raw), ("think".to_string(), "working. done".to_string()));
        assert_eq!(split_glimmer_response(" to=self<|message|>cut off"), ("cut off".to_string(), String::new()));
        assert_eq!(split_glimmer_response("plain text"), (String::new(), "plain text".to_string()));
    }
}
