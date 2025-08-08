from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="true-intent",
    version="0.1.0",
    author="True Intent Team",
    author_email="team@trueintent.ai",
    description="Open source AI agent verification for digital advertising",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/zhew1118/true-intent",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "fastapi>=0.68.0",
        "uvicorn>=0.15.0",
        "pydantic>=1.8.0",
        "pandas>=1.3.0",
        "xgboost>=1.5.0",
        "torch>=1.10.0",
        "transformers>=4.15.0",
        "regex>=2021.11.10",
        "aiohttp>=3.8.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=21.9b0",
            "flake8>=3.9.0",
            "pytest-cov>=2.12.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "true-intent=true_intent.cli:main",
        ],
    },
)