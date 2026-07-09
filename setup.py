from setuptools import setup, find_packages

setup(
    name="athena",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[],
    python_requires=">=3.9",
    author="ATHENA Team",
    description="AI-powered athlete intelligence platform.",
    classifiers=["Programming Language :: Python :: 3"],
)
