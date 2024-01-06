import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="pref",
    version="1.0.0",
    author="Yoonsoo Nam",
    author_email="yoonsoo.nam@gmail.com",
    description="Feature visualization via eigenfunction projection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/",
    download_url="https://github.com/",
    install_requires=[
        'numpy',
        'torch',
        'torchvision',
        'pyyaml',
        'matplotlib'
      ],
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.6',
    torch_requires='>=2.0',
)