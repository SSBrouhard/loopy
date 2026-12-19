//! Checks run before the template can discard roles, media or tool metadata.

use std::collections::HashSet;

use super::*;

pub(super) struct Problem {
    pub status: StatusCode,
    pub code: &'static str,
    pub param: Option<&'static str>,
    pub message: String,
}

impl Problem {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            param: None,
            message: message.into(),
        }
    }

    pub fn field(param: &'static str, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            param: Some(param),
            ..Self::new(StatusCode::BAD_REQUEST, code, message)
        }
    }

    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self::field(param, "invalid_value", message)
    }
}

pub(super) fn model(state: &AppState, id: &str) -> Result<(), Problem> {
    if id == state.model_id || state.model_aliases.iter().any(|alias| alias == id) {
        return Ok(());
    }
    Err(Problem {
        param: Some("model"),
        ..Problem::new(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!(
                "Unknown model. Use '{}' or an alias from /v1/models.",
                state.model_id
            ),
        )
    })
}

fn text_part(part: &Value) -> bool {
    part.is_string()
        || (matches!(part["type"].as_str(), Some("text" | "input_text"))
            && part["text"].is_string())
}

fn text(value: &Value) -> bool {
    value.is_string()
        || value
            .as_array()
            .is_some_and(|parts| !parts.is_empty() && parts.iter().all(text_part))
}

fn named(value: &Value) -> bool {
    value.as_str().is_some_and(|s| !s.trim().is_empty())
}

fn tools_supported(arch: ModelArch, uses_tools: bool) -> Result<(), Problem> {
    if arch == ModelArch::Inkling2 && uses_tools {
        return Err(Problem::field(
            "tools",
            "unsupported_parameter",
            "Inkling 2 does not support tool definitions or tool history.",
        ));
    }
    Ok(())
}

fn check_choice(names: &HashSet<&str>, selected: Option<&str>) -> Result<(), Problem> {
    if names.is_empty() || selected.is_some_and(|name| !names.contains(name)) {
        return Err(Problem::invalid(
            "tool_choice",
            "Choose a function declared in tools.",
        ));
    }
    Ok(())
}

pub(super) fn chat(req: &ChatCompletionRequest, arch: ModelArch) -> Result<(), Problem> {
    if req.max_completion_tokens == Some(0) {
        return Err(Problem::invalid(
            "max_completion_tokens",
            "max_completion_tokens must be positive.",
        ));
    }
    if req.logprobs == Some(true) || req.top_logprobs.is_some() {
        return Err(Problem::field(
            "logprobs",
            "unsupported_parameter",
            "Log probabilities are unavailable.",
        ));
    }
    if req.max_completion_tokens.is_some() && req.max_tokens.is_some() {
        return Err(Problem::invalid(
            "max_tokens",
            "Send either max_tokens or max_completion_tokens.",
        ));
    }
    if req
        .reasoning_effort
        .as_deref()
        .is_some_and(|s| ReasoningEffort::from_str_opt(s).is_none())
    {
        return Err(Problem::invalid(
            "reasoning_effort",
            "Use off, low, medium, high or xhigh.",
        ));
    }
    if let Some(format) = &req.response_format {
        match format.kind.as_deref() {
            Some("text") => {}
            Some("json_object" | "json_schema") if arch == ModelArch::Inkling2 => {
                return Err(Problem::field(
                    "response_format",
                    "unsupported_parameter",
                    "Inkling 2 only supports text output.",
                ))
            }
            Some("json_object") => {}
            Some("json_schema") if format.json_schema.as_ref().is_some_and(Value::is_object) => {}
            _ => {
                return Err(Problem::invalid(
                    "response_format",
                    "Use text, json_object or json_schema with a json_schema object.",
                ))
            }
        }
    }
    for (i, msg) in req.messages.iter().enumerate() {
        let role = msg.role.trim().to_ascii_lowercase();
        if !matches!(
            role.as_str(),
            "system" | "developer" | "user" | "assistant" | "model" | "tool"
        ) {
            return Err(Problem::invalid(
                "messages",
                format!("Unknown messages[{i}].role."),
            ));
        }
        let calls = msg.tool_calls.as_deref().unwrap_or_default();
        tools_supported(arch, role == "tool" || !calls.is_empty())?;
        if !calls.is_empty()
            && (!matches!(role.as_str(), "assistant" | "model")
                || calls
                    .iter()
                    .any(|call| call.function.name.trim().is_empty()))
        {
            return Err(Problem::invalid(
                "messages",
                format!("Invalid messages[{i}].tool_calls."),
            ));
        }
        if role == "tool"
            && msg
                .tool_call_id
                .as_deref()
                .is_none_or(|id| id.trim().is_empty())
        {
            return Err(Problem::invalid(
                "messages",
                format!("messages[{i}] needs a tool_call_id."),
            ));
        }
        match &msg.content {
            None if !calls.is_empty() => {}
            Some(value) if text(value) => {}
            _ => {
                return Err(Problem::invalid(
                    "messages",
                    format!("messages[{i}].content must be a string or an array of text parts."),
                ))
            }
        }
    }
    let mut names = HashSet::new();
    for item in req.tools.iter().flatten() {
        if item.kind.as_deref().is_some_and(|kind| kind != "function") {
            return Err(Problem::invalid(
                "tools",
                "Only function tools are supported.",
            ));
        }
        let Some(f) = item.function.as_ref().filter(|f| !f.name.trim().is_empty()) else {
            return Err(Problem::invalid(
                "tools",
                "Each tool needs a function name.",
            ));
        };
        if f.parameters.as_ref().is_some_and(|v| !v.is_object()) || !names.insert(f.name.as_str()) {
            return Err(Problem::invalid(
                "tools",
                "Use unique names and object parameter schemas.",
            ));
        }
    }
    if let Some(choice) = &req.tool_choice {
        match choice.as_str() {
            Some("none") => return Ok(()),
            Some("auto") => {}
            Some("required") => check_choice(&names, None)?,
            None if choice["type"] == "function" && named(&choice["function"]["name"]) => {
                check_choice(&names, choice["function"]["name"].as_str())?
            }
            _ => {
                return Err(Problem::invalid(
                    "tool_choice",
                    "Use auto, none, required or a named function.",
                ))
            }
        }
    }
    tools_supported(arch, !names.is_empty())
}

pub(super) fn messages(req: &AnthropicMessagesRequest, arch: ModelArch) -> Result<(), Problem> {
    if req.system.as_ref().is_some_and(|value| !text(value)) {
        return Err(Problem::invalid(
            "system",
            "Use a string or an array of text blocks for system.",
        ));
    }
    if let Some(config) = &req.thinking {
        if !matches!(config.kind.as_deref(), Some("enabled" | "disabled")) {
            return Err(Problem::invalid(
                "thinking",
                "Use thinking.type enabled or disabled.",
            ));
        }
    }
    for (i, msg) in req.messages.iter().enumerate() {
        if !matches!(msg.role.as_str(), "user" | "assistant") {
            return Err(Problem::invalid(
                "messages",
                format!("messages[{i}].role must be user or assistant. Pass system separately."),
            ));
        }
        if msg.content.is_string() {
            continue;
        }
        let Some(blocks) = msg.content.as_array().filter(|b| !b.is_empty()) else {
            return Err(Problem::invalid(
                "messages",
                format!("Invalid messages[{i}].content."),
            ));
        };
        for (j, block) in blocks.iter().enumerate() {
            match (msg.role.as_str(), block["type"].as_str()) {
                (_, Some("text")) if block["text"].is_string() => {}
                ("assistant", Some("thinking")) if block["thinking"].is_string() => {}
                ("assistant", Some("tool_use"))
                    if named(&block["id"])
                        && named(&block["name"])
                        && block["input"].is_object() =>
                {
                    tools_supported(arch, true)?
                }
                ("user", Some("tool_result"))
                    if named(&block["tool_use_id"]) && block.get("content").is_none_or(text) =>
                {
                    tools_supported(arch, true)?
                }
                _ => {
                    return Err(Problem::invalid(
                        "messages",
                        format!("Invalid or unsupported block at messages[{i}].content[{j}]."),
                    ))
                }
            }
        }
    }
    let mut names = HashSet::new();
    for tool in req.tools.iter().flatten() {
        if tool.name.trim().is_empty()
            || !names.insert(tool.name.as_str())
            || !tool.input_schema.as_ref().is_some_and(Value::is_object)
        {
            return Err(Problem::invalid(
                "tools",
                "Each tool needs a unique name and an input_schema object.",
            ));
        }
    }
    if let Some(choice) = &req.tool_choice {
        match choice["type"].as_str() {
            Some("none") => return Ok(()),
            Some("auto") => {}
            Some("any") => check_choice(&names, None)?,
            Some("tool") if named(&choice["name"]) => {
                check_choice(&names, choice["name"].as_str())?
            }
            _ => {
                return Err(Problem::invalid(
                    "tool_choice",
                    "Use auto, none, any or a named tool.",
                ))
            }
        }
    }
    tools_supported(arch, !names.is_empty())
}
