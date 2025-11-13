
# Virtual Environment and libraries installation

To use this program, it is recommended to work in a virtual environment and install the required libraries and packages in there.

## With venv + pip

**venv** is a module that supports creating virtual environments.  
**pip** is the package installer for **Python** that downloads packets from *PyPI*.

To create a virtual environment, you can run
```shell
python3 -m venv .venv
```

### Activation
To activate it, you may run, depending on your OS :

- For MacOS and Linux :
```shell
source .venv/bin/activate
```
- For Windows:
```shell
.venv\Scripts\activate
```
You should now see a `(.venv)` at the beginning of your command line.


### Installation
Then, to install required packets, you may run the following command:

```shell
pip install -r requirements.txt
```

To get out of the virtual environment, you can use the command `deactivate`

## With conda

**conda** is a package manager that can also create isolated environments, has its own channels and does not depend on *PyPI*. It can also manage non-Python dependencies.

To create a virtual environment **local to the project** that contains all the required dependencies, you can run the following command in a conda prompt when located in the project : 
```shell
conda env create -f environment.yml --prefix ./cvenv
```

### Activation
To activate it, you may run :
```shell
conda activate ./cvenv
```
You should see a `(cvenv)` at the beginning of your command line.

To get out of the virtual environment, you can use the command `conda deactivate`
