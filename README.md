# True Intent - AI Agent Verification for Digital Advertising

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Discord](https://img.shields.io/discord/YOUR_DISCORD_ID?label=Discord&logo=discord)](https://discord.gg/YOUR_INVITE)
[![Contributors](https://img.shields.io/github/contributors/zhew1118/true-intent)](https://github.com/zhew1118/true-intent/graphs/contributors)

## 🎯 Problem

The rise of AI agents in digital advertising (like conversational ads and AI chatbots) creates a new fraud vector: AI agents talking to other AI agents, inflating engagement metrics without any real human involvement.

Current bot detection tools can't identify sophisticated AI agents. We're building the solution.

## 🚀 Solution

True Intent is an open-source verification layer that detects whether interactions are from genuine humans or AI agents. Think of it as DoubleVerify for the AI era.

### Core Features
- 🤖 Real-time AI agent detection
- 📊 Conversation pattern analysis  
- 🔍 Behavioral verification
- ⚡ <50ms API response time
- 🛡️ Privacy-first design (no PII storage)

## 📦 Installation

### From Source (Development)

```bash
git clone https://github.com/zhew1118/true-intent.git
cd true-intent
pip install -e ".[dev]"
```

### PyPI (Coming Soon)

```bash
pip install true-intent
