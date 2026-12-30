from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
REQUIREMENTS_FILE = ROOT / "requirements.txt"


def get_requirements(file_path: Path = REQUIREMENTS_FILE) -> list[str]:
    with file_path.open(encoding="utf-8") as requirements:
        return [
            line.strip()
            for line in requirements
            if line.strip() and not line.lstrip().startswith("#") and line.strip() != "-e ."
        ]


setup(
    name="mlproject",
    version="0.0.1",
    author="Krish Naik (reference project)",
    packages=find_packages(),
    install_requires=get_requirements(),
    python_requires=">=3.10,<3.11",
)
