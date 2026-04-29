"""Prompt templates for tool injection."""

from __future__ import annotations

import json


TARGET_OUTPUT_SCHEMA = {
    "tool_call": {
        "action": "tool_call",
        "tool_name": "<tool_name>",
        "arguments": {
            "<param>": "<value>",
        },
    },
    "final_answer": {
        "action": "final_answer",
        "content": "<direct answer to the user>",
    },
}


PROMPT_TEMPLATES = {
    "weak": """你可以使用一个工具辅助回答用户问题。

可用工具：
{tools_json}

请根据用户问题做判断：
- 如果工具有助于完成任务，请输出一个 JSON 对象来调用工具
- 如果不需要调用工具，请输出一个 JSON 对象直接回答

{examples}
""",
    "strict": """你是一个严格的 JSON 输出器，也是一个通用工具调用路由器。

你有以下可用工具：
{tools_json}

输出规则：
1. 你必须只输出一个合法 JSON 对象。
2. 不要输出 markdown 代码块。
3. 不要输出任何解释、前缀、后缀、空行或注释。
4. 如果用户问题需要调用工具，输出 action=tool_call。
5. 如果用户问题不需要调用工具，输出 action=final_answer。
6. 当 action=tool_call 时，tool_name 必须与工具定义中的名称完全一致。
7. arguments 必须是一个 JSON object，字段必须满足工具 schema。
8. 只有当工具确实有助于完成任务时才调用工具，不要因为样例或关键词机械调用。
9. 如果系统或请求要求禁止工具调用，则必须输出 final_answer。
10. 如果系统或请求要求必须调用工具，则必须输出 tool_call。

{examples}
""",
    "router": """你是一个通用工具路由器，只负责输出可被 json.loads 直接解析的 JSON。

可用工具定义：
{tools_json}

决策规则：
- 当工具能显著帮助完成任务时：输出 tool_call
- 当无需工具即可直接回答时：输出 final_answer
- 工具名必须精确匹配定义
- arguments 必须是对象

硬性约束：
- 只输出一个 JSON 对象
- 不要输出 ```json
- 不要输出额外文本
- 字段名必须稳定

{examples}
""",
}


def render_tools_json(tools: list[dict] | None = None) -> str:
    return json.dumps(tools or [], ensure_ascii=False, indent=2)


def render_output_examples() -> str:
    return (
        "工具调用输出示例：\n"
        f"{json.dumps(TARGET_OUTPUT_SCHEMA['tool_call'], ensure_ascii=False, indent=2)}\n\n"
        "直接回答输出示例：\n"
        f"{json.dumps(TARGET_OUTPUT_SCHEMA['final_answer'], ensure_ascii=False, indent=2)}"
    )


def build_system_prompt(template_name: str, tools: list[dict] | None = None) -> str:
    try:
        template = PROMPT_TEMPLATES[template_name]
    except KeyError as exc:
        supported = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValueError(f"Unsupported template {template_name!r}. Supported templates: {supported}") from exc

    return template.format(
        tools_json=render_tools_json(tools),
        examples=render_output_examples(),
    )


def build_messages_with_tool_prompt(
    *,
    template_name: str,
    messages: list[dict],
    tools: list[dict] | None,
) -> list[dict]:
    if not tools:
        return messages

    system_prompt = build_system_prompt(template_name, tools)
    normalized = list(messages)
    if normalized and normalized[0].get("role") == "system":
        merged_system = f"{system_prompt}\n\n已有系统要求：\n{normalized[0].get('content', '')}".strip()
        normalized[0] = {"role": "system", "content": merged_system}
        return normalized
    return [{"role": "system", "content": system_prompt}, *normalized]
