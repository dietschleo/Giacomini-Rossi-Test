from setuptools import setup, find_packages

setup(
    name="giacomini-rossi-test",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "scikit-learn"
    ],
)
