from setuptools import setup, find_packages

setup(
    name="cv-data-tools",  # pip 包名
    version="0.1.0",
    description="Computer vision dataset and video processing toolkit",
    author="Gao Xiao Liu",
    packages=find_packages(include=["cv_data_tools", "cv_data_tools.*"]),
    package_data={"cv_data_tools": ["config/config.json", "scripts/*.sh"]},
    include_package_data=True,
    install_requires=[
        "opencv-python",
        "click",
        "colorlog",
        "numpy",
        "Pillow",
        "paramiko",
        "PyYAML",
        "tqdm",
        "zstandard",
    ],
    extras_require={
        "foreground": ["torch", "transformers", "ultralytics", "huggingface-hub"],
    },
    entry_points={
        "console_scripts": [
            "cvtools=cv_data_tools.cli:cli",  # CLI命令名=模块路径:函数
        ],
    },
    python_requires=">=3.10",
)
