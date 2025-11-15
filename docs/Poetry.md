# Conda

Conda is an open source package management system and environment management system for installing multiple versions of software packages and their dependencies and switching easily between them. It works on Linux, OS X and Windows, and was created for Python programs but can package and distribute any software.

## Anaconda

**Anaconda** is a distribution of **Python** that uses the environment and package manager **conda**, along with more than 250 packets and libraries already installed (like *numpy*, *pandas*, *jupyter*, *scipy*, *matplotlib*, etc.).  
It is heavy and usually not recommended for small local projects.


## Miniconda

Miniconda is a miniature installation of **Anaconda** that includes only **conda**, **Python**, the packages they both depend on and a small number of other useful packages.

It is a minimal environment on which you can install packages with the `conda install` command.

To install miniconda, you can run the commands below depending on your OS.

After installing Miniconda with the commands below, restart your terminal so that conda is available, then run:

```bash
conda --version
```

### Windows:
- Command Prompt:
```bash
curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe -o miniconda.exe

start /wait "" miniconda.exe /InstallationType=JustMe /AddToPath=1 /RegisterPython=1 /S /D=%USERPROFILE%\miniconda3

del miniconda.exe
```
- PowerShell:
```bash
Invoke-WebRequest `
  -Uri "https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe" `
  -OutFile "$env:USERPROFILE\miniconda-installer.exe"

Start-Process "$env:USERPROFILE\miniconda-installer.exe" -ArgumentList "/InstallationType=JustMe","/AddToPath=1","/RegisterPython=1","/S","/D=$env:USERPROFILE\Miniconda3" -Wait

& "$env:USERPROFILE\Miniconda3\Scripts\conda.exe" init powershell
```

### MacOS:
- Apple Silicon:
```bash
mkdir -p "$HOME/miniconda3"

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh -O "$HOME/miniconda3/miniconda.sh"

bash "$HOME/miniconda3/miniconda.sh" -b -u -p "$HOME/miniconda3"
rm "$HOME/miniconda3/miniconda.sh"

"$HOME/miniconda3/bin/conda" init "$(basename "$SHELL")"
```
- Intel:
```bash
mkdir -p "$HOME/miniconda3"

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh -O "$HOME/miniconda3/miniconda.sh"

bash "$HOME/miniconda3/miniconda.sh" -b -u -p "$HOME/miniconda3"
rm "$HOME/miniconda3/miniconda.sh"

"$HOME/miniconda3/bin/conda" init "$(basename "$SHELL")"
```

### Linux:
- x86 :
```bash
mkdir -p "$HOME/miniconda3"

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$HOME/miniconda3/miniconda.sh"

bash "$HOME/miniconda3/miniconda.sh" -b -u -p "$HOME/miniconda3"
rm "$HOME/miniconda3/miniconda.sh"

"$HOME/miniconda3/bin/conda" init bash
```
- AWS Graviton2/ARM64 :
```bash
mkdir -p "$HOME/miniconda3"

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh -O "$HOME/miniconda3/miniconda.sh"

bash "$HOME/miniconda3/miniconda.sh" -b -u -p "$HOME/miniconda3"
rm "$HOME/miniconda3/miniconda.sh"

"$HOME/miniconda3/bin/conda" init bash
```
- IBMZ/LinuxOne/s390x :
```bash
mkdir -p "$HOME/miniconda3"

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-s390x.sh -O "$HOME/miniconda3/miniconda.sh"

bash "$HOME/miniconda3/miniconda.sh" -b -u -p "$HOME/miniconda3"
rm "$HOME/miniconda3/miniconda.sh"

"$HOME/miniconda3/bin/conda" init bash
```
