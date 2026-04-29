# GenAI2Codex

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Powered by uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

**GenAI2Codex** 是一个专门为 ShanghaiTech GenAI 平台设计的本地协议转换适配器。它将校内网页端模型封装为标准的 OpenAI 兼容接口，旨在助力开发者在 **Codex** 等主流 Agent 环境中无缝调用旗舰模型。

---

## ✨ 项目特性

* **旗舰模型直达**：支持 `DeepSeek-v4`, `GPT-5.5`, `GLM-5.1` 等校内顶尖模型。
* **深度适配 Codex**：目前已完美兼容 OpenAI 的新一代 `/v1/responses` 及 `/v1/models` 接口。
* **Agent 友好**：补齐了网页接口缺失的 Tool Calling 能力，让模型像真正的 Agent 一样工作。
* **开发中特性**：正在积极开发 Anthropic 兼容接口，以支持 `Claude Code` 等生态。



![](images/codex-models.png)
![](images/codex-chat.png)

---

## 🛠️ 环境准备与启动

项目使用 [uv](https://github.com/astral-sh/uv) 进行依赖管理，确保你已安装 `uv`。

### 1. 获取 GenAI Access Token
1.  登录 [ShanghaiTech GenAI 对话平台](https://genai.shanghaitech.edu.cn/dialogue)。
2.  在对话框随便发送一条消息。
3.  按 `F12` 打开浏览器开发者工具，切换到 **Network (网络)** 面板。
4.  找到对应的聊天请求（通常是 `chat` 或 `dialogue` 相关接口）。
5.  在 **Request Headers (请求头)** 中复制 `x-access-token` 的值。

![](images/chrome.png)

### 2. 启动服务
在终端运行以下命令：

```bash
# 使用 uv 自动创建环境并启动
uv run python -m genai2codex.main --token "你的_x-access-token" --host 127.0.0.1 --port 5001
```
服务启动后，本地 API 地址为：`http://127.0.0.1:5001/v1`

---

## ⚙️ 配置 Codex

您需要首先安装 Codex CLI :
```bash
npm install -g @openai/codex
```

根据您的操作系统，请选择对应的配置方案。

### Windows 用户

**1. 配置文件路径** : 打开或创建文件
`%USERPROFILE%/.codex/config.toml`

**2. 写入内容**
```toml
model_provider = "GenAI"
model = "glm-5.1"

[model_providers.GenAI]
name = "GenAI"
base_url = "http://127.0.0.1:5001/v1"
wire_api = "responses"   

[model_providers.GenAI.auth]
command = "powershell"
args = ["-NoProfile", "-Command", "[Console]::Out.Write('dummy-token')"]
```

---

### MacOS / Linux 用户

**1. 配置文件路径** : 打开或创建文件
`~/.codex/config.toml`

**2. 写入内容**
```toml
model_provider = "GenAI"
model = "glm-5.1"
network_access = "enabled"
disable_response_storage = true 
model_verbosity = "high"
model_reasoning_effort = "none"
approvals_reviewer = "user"

[model_providers.GenAI]
name = "GenAI"
base_url = "http://127.0.0.1:5001/v1"
wire_api = "responses" 
requires_openai_auth = false
supports_websockets = false

[model_providers.GenAI.auth]
command = "sh"
args = ["-lc", "printf dummy"]
timeout_ms = 3000
refresh_interval_ms = 300000
```

**现在您可以启动 Codex CLI 并使用 GenAI 模型愉快 Vibe Coding 了!**

```bash
> codex
```
---

### ⚠️ 数据修正与反馈

为避免 GenAI 平台在处理特定文本时服务异常，本适配器会自动执行以下转换：
* **裸方括号**：`[...]` $\rightarrow$ `[...].`
* **特殊 Token**：`<|endoftext|>` $\rightarrow$ `<endoftext>`, `<|endofprompt|>` $\rightarrow$ `<endofprompt>`

**遇到其他错误？** 若发现新的字符导致服务异常，欢迎[提交 Issue](https://github.com/Rainy-14b/GenAI2Codex/issues)反馈

---

## 🙏 鸣谢

本项目的 GenAI API 接入深度参考了 [GenAI2OpenAI](https://github.com/ShanghaitechGeekPie/GenAI2OpenAI) 项目。

> GenAI 是一个基于 Flask 的聊天机器人接口服务，兼容 OpenAI 的聊天完成接口，利用上海科技大学的 GenAI API 进行智能对话。项目通过封装 GenAI API，支持流式响应和普通响应，从而方便客户端集成与调用。该项目适合开发具有中文支持及本地化需求的智能聊天机器人应用。


---

## ⚠️ 免责声明

1. 本项目仅供技术交流与学术研究使用。
2. 用户需遵守 GenAI 平台相关规定。
3. 本工具仅作为协议转换中转，不存储任何用户对话隐私数据。
4. 使用本项目产生的任何后果由使用者自行承担，开发者不为您承担任何责任。








