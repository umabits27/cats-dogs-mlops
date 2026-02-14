from setuptools import setup, find_packages

setup(
    name="cats-dogs-classifier",
    version="0.1.0",
    description="MLOps pipeline for Cats vs Dogs classification",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "fastapi>=0.104.1",
        "uvicorn>=0.24.0",
        "mlflow>=2.8.1",
        "dvc>=3.30.0",
        "kaggle>=1.5.16",
    ],
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)
