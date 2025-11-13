# Conda

Conda is an open source package management system and environment management system for installing multiple versions of software packages and their dependencies and switching easily between them. It works on Linux, OS X and Windows, and was created for Python programs but can package and distribute any software.

## Anaconda

**Anaconda** is a distribution of **Python** that uses the environment and package manager **conda**, along with more than 250 packets and libraries already installed (like *numpy*, *pandas*, *jupyter*, *scipy*, *matplotlib*, etc.).  
It is heavy and usually not recommended for small local projects.


## Miniconda

Miniconda is a miniature installation of **Anaconda** that includes only **conda**, **Python**, the packages they both depend on and a small number of other useful packages.

It is a minimal environment on which you can install packages with the `conda install` command.

To install miniconda, you can run the following commands depending on your OS :

### Windows:
- Command Prompt:
```bash
Invoke-WebRequest -Uri "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe" -outfile ".\Downloads\Miniconda3-latest-Windows-x86_64.exe"
```
- PowerShell:
```bash
curl https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe --output .\Downloads\Miniconda3-latest-Windows-x86_64.exe
```

### MacOS:
- Apple Silicon:
```bash
curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh
```
- Intel:
```bash
curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh
```

### Linux:
- x86 :
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
```
- AWS Graviton2/ARM64 :
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh
```
- IBMZ/LinuxOne/s390x :
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-s390x.sh
```
