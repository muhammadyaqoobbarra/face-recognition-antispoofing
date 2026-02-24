"""Setup configuration for face recognition anti-spoofing package."""
from setuptools import setup, find_packages

setup(
    name="face-recognition-antispoofing",
    version="1.0.0",
    description="Real-Time Face Recognition with Anti-Spoofing",
    author="Your Name",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "opencv-python>=4.8.0",
        "face-recognition>=1.3.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "tabulate>=0.9.0",
    ],
    entry_points={
        "console_scripts": [
            "facerec=main:main",
            "facerec-manage=manage_faces:main",
        ],
    },
)
