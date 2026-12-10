from setuptools import find_packages, setup


setup(
    name="matcher",
    version="1.0.0",
    description="Fuzzy name matching for DSAN 5400",
    packages=find_packages(exclude=("tests", "tests.*")),
    python_requires=">=3.10",
    install_requires=[
        "matplotlib>=3.7,<4",
        "numpy>=1.24,<3",
        "rapidfuzz>=3,<4",
        "scikit-learn>=1.3,<2",
    ],
    extras_require={"dev": ["pytest>=7,<10"]},
    entry_points={"console_scripts": ["name-matcher=matcher.bin.main:main"]},
)
