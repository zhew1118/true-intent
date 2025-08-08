# Contributing to True Intent

Thank you for your interest in contributing to True Intent! We're building this together as a community to fight AI-generated fraud in digital advertising.

## 🎯 Our Mission

Create the most accurate, transparent, and trusted AI agent detection system for the digital advertising ecosystem.

## 🚀 Getting Started

1. **Fork the repository**
2. **Set up your development environment:**
```bash
git clone https://github.com/YOUR_USERNAME/true-intent.git
cd true-intent
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

3. **Run tests to ensure everything works:**
```bash
pytest tests/
```

## 🏗️ What We Need Help With

### High Priority
- **Detection Algorithms**: New methods to identify AI agents
- **Model Fingerprinting**: Identifying specific AI models (GPT-4, Claude, etc.)
- **Performance Optimization**: Making detection faster
- **Test Data**: Contributing conversation samples (anonymized)

### Medium Priority
- **Documentation**: Improving guides and API docs
- **SDKs**: JavaScript, Go, Ruby implementations
- **Dashboard**: React-based monitoring UI
- **Integrations**: Connectors for ad platforms

### Always Welcome
- Bug fixes
- Performance improvements
- Test coverage
- Documentation updates

## 📝 Development Process

1. **Check existing issues** or create a new one
2. **Discuss major changes** in issues before implementing
3. **Write tests** for new features
4. **Follow code style** (we use Black for Python)
5. **Update documentation** if needed
6. **Submit PR** with clear description

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_detectors.py

# Run API tests (requires server)
python -m src.api.server &  # Start server in background
pytest tests/test_api.py
```

## 💻 Code Style

We use Black for Python formatting:
```bash
black src/ tests/ examples/
```

Run linting:
```bash
flake8 src/ tests/
```

## 🔄 Pull Request Process

1. **Update the README.md** with details of changes if needed
2. **Add tests** for new functionality
3. **Ensure all tests pass**
4. **Update documentation**
5. **Request review** from maintainers

### PR Title Format
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation changes
- `test:` Test additions/changes
- `perf:` Performance improvements
- `refactor:` Code refactoring

## 🏆 Recognition

Contributors who submit merged PRs will be:
- Added to our [CONTRIBUTORS.md](CONTRIBUTORS.md) file
- Eligible for cloud service credits
- Invited to our private contributor Discord channel
- Considered for our monthly contributor spotlight

## 📊 Sharing Data

If you have access to conversation data that could help improve detection:

1. **Anonymize completely** (no PII, company info, etc.)
2. **Label accurately** (human vs AI, which model if known)
3. **Share via**:
   - Pull request to `/data/community/`
   - Our data submission form (coming soon)
   - Discord #data-contribution channel

## 🤝 Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them get started
- Focus on what's best for the community
- Show empathy towards other community members

## 📬 Getting Help

- **GitHub Issues**: Use GitHub issues for bugs/features
- **Discussions**: Use GitHub Discussions for questions
- **Email**: contributors@trueintent.ai

## 🎉 Your First Contribution

Look for issues tagged with `good first issue` or `help wanted`.

Not sure where to start? Here are some ideas:
- Add a new detection pattern for a specific AI model
- Improve documentation with examples
- Add test cases for edge scenarios
- Optimize a slow function

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for helping us build a more transparent and trustworthy digital advertising ecosystem!** 🚀