from setuptools import setup, find_packages

setup(
    name="quick-vasion",
    version="0.1.0",
    description="Quick-Vasion video understanding and scene graph tools",
    author="SCAR Group Team",
    author_email="Dev.Abdelrhman@icloud.com",
    maintainer="SCAR Group Team",
    maintainer_email="Dev.Abdelrhman@icloud.com",
    packages=find_packages(),
    install_requires=[
        "torch",
        "torchvision",
        "scikit-learn",
        "numpy",
        "matplotlib",
        "Pillow",
        "tqdm",
        "opencv-python",
        # Add other dependencies as needed
    ],
    python_requires=">=3.10",
    include_package_data=True,
    zip_safe=False,
)
