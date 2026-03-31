from setuptools import setup, find_packages

setup(
    name="privacy-ids",
    version="1.0.0",
    description="Privacy-Preserving IDS for SDN using Paillier HE + ML",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "tensorflow>=2.10",
        "scikit-learn>=1.0",
        "python-paillier>=1.5",
        "numpy>=1.21",
        "pandas>=1.3",
        "matplotlib>=3.4",
    ],
    entry_points={
        "console_scripts": [
            "ids-train=scripts.train:main",
            "ids-predict=scripts.predict:main",
            "ids-monitor=scripts.monitor:main",
        ],
    },
    python_requires=">=3.8",
)
