# Documentation Directory

This directory contains documentation, figures, tables, and LaTeX files for the SSM_PF (State Space Models and Particle Filtering) project. The project implements a comprehensive pipeline from classical filtering to particle flows and differentiable particle filtering.

## Directory Structure

```
docs/
├── README.md                    # This file
├── report.md                    # Main project report (in Chinese)
├── sv_rb_models.tex            # LaTeX documentation for SV and Range-Bearing models
├── latex_example.tex           # LaTeX template/example file
├── part1/                       # Part 1 documentation and results
│   ├── 1_warmup/               # Warmup exercises (data generation, KF, EKF, UKF, PF)
│   ├── 2_deterministic_kernel_flows/  # Deterministic kernel flows (EDH, LEDH, KPFF)
│   ├── captions.md             # Figure captions for Part 1
│   ├── figure_captions.md      # Additional figure captions
│   ├── README.md               # Part 1 detailed documentation
│   └── tables/                 # Numerical results tables
└── part2/                       # Part 2 documentation and results
    ├── 1_stochastic_particle_flow/    # Stochastic particle flow methods
    ├── 2_differentiable_pf/          # Differentiable particle filtering
    ├── captions.md             # Figure captions for Part 2
    ├── part3/                  # Additional Part 3 results
    ├── part4/                  # Additional Part 4 results
    └── tables/                 # Numerical results tables
```

## File Descriptions

### Main Documentation Files

- **`report.md`**: Main project report in Chinese, covering the complete project overview, structure, completion status, and technical details.

- **`sv_rb_models.tex`**: LaTeX documentation describing two key nonlinear state space models:
  - **Stochastic Volatility (SV) Model**: A canonical nonlinear and non-Gaussian state space model for financial econometrics
  - **Range-Bearing (RB) Tracking Model**: A standard nonlinear tracking model for radar, sonar, and robotics applications

- **`latex_example.tex`**: LaTeX template/example file for documentation.

### Part 1 Documentation

Part 1 focuses on linear-Gaussian state space models and deterministic kernel flows:

- **`part1/1_warmup/`**: Contains results and documentation for:
  - Data generation (LGSSM)
  - Kalman filter analysis
  - Nonlinear SSM models
  - EKF/UKF implementations
  - Particle filter implementations
  - Performance comparisons

- **`part1/2_deterministic_kernel_flows/`**: Contains results for:
  - EDH, LEDH, and PF-PF methods
  - Kernel particle flow filter (KPFF)
  - Comparison analyses

### Part 2 Documentation

Part 2 focuses on stochastic particle flows and differentiable particle filtering:

- **`part2/1_stochastic_particle_flow/`**: Results for stochastic particle flow methods
- **`part2/2_differentiable_pf/`**: Results for differentiable particle filtering approaches

## Environment Setup

### Python Virtual Environment (`tf_env`)

This project uses a Python virtual environment named `tf_env` located at the project root. The environment is configured with Python 3.10.16.

#### Activating the Virtual Environment

**For Bash/Zsh:**
```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF
source tf_env/bin/activate
```

**For Csh/Tcsh:**
```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF
source tf_env/bin/activate.csh
```

**For Fish:**
```bash
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF
source tf_env/bin/activate.fish
```

**For PowerShell (Windows):**
```powershell
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF
tf_env\bin\Activate.ps1
```

When activated, your prompt will show `(tf_env)` to indicate the virtual environment is active.

#### Deactivating the Virtual Environment

Simply run:
```bash
deactivate
```

#### Installing Packages in `tf_env`

Once the virtual environment is activated, you can install packages using `pip`:

```bash
# Activate the environment first
source tf_env/bin/activate

# Upgrade pip (recommended)
pip install --upgrade pip

# Install packages individually
pip install numpy
pip install scipy
pip install matplotlib
pip install seaborn
pip install torch
pip install tensorflow
pip install jupyter
pip install tqdm

# Or install from a requirements file (if available)
pip install -r requirements.txt
```

#### Common Packages for This Project

Based on the project structure and dependencies, you may need:

**Core Scientific Computing:**
```bash
pip install numpy scipy matplotlib seaborn
```

**Machine Learning:**
```bash
pip install torch torchvision tensorflow tensorflow-probability
```

**Utilities:**
```bash
pip install tqdm jupyter ipython
```

**For FilterFlow (external dependency):**
```bash
pip install absl-py dm-sonnet gast==0.3.3 graphs sonnet tensorflow_estimator
```

#### Creating a Fresh Virtual Environment (Optional)

If you need to recreate the virtual environment:

```bash
# Navigate to project root
cd /vast/projects/dyer1/lab/user/zihao/SSM_PF

# Remove old environment (if exists)
rm -rf tf_env

# Create new virtual environment with Python 3.10
python3.10 -m venv tf_env

# Activate the new environment
source tf_env/bin/activate

# Install packages
pip install --upgrade pip
# Then install required packages as listed above
```

#### Verifying Installation

To verify packages are installed correctly:

```bash
# Activate environment
source tf_env/bin/activate

# Check Python version
python --version  # Should show Python 3.10.16

# Check installed packages
pip list

# Test imports
python -c "import numpy; import scipy; import torch; print('All imports successful')"
```

## Environment Information

- **Python Version**: 3.10.16
- **Virtual Environment Path**: `/vast/projects/dyer1/lab/user/zihao/SSM_PF/tf_env`
- **Base Python**: `/vast/projects/dyer1/lab/user/zihao/tsdiff310/bin`
- **System Site Packages**: Disabled (isolated environment)

## Usage Notes

1. **Always activate the virtual environment** before running any project scripts or notebooks.

2. **Package isolation**: The `tf_env` environment is isolated from system packages (`include-system-site-packages = false`), so all dependencies must be installed within the virtual environment.

3. **Jupyter Notebooks**: If using Jupyter notebooks, you may need to install the IPython kernel:
   ```bash
   source tf_env/bin/activate
   pip install ipykernel
   python -m ipykernel install --user --name=tf_env --display-name "Python (tf_env)"
   ```

4. **TensorFlow compatibility**: The project uses TensorFlow (as indicated by the `tf_env` name). Ensure TensorFlow version compatibility with your Python version and CUDA setup if using GPU acceleration.

## Troubleshooting

### Issue: "command not found: python"
- Ensure the virtual environment is activated
- Check that Python 3.10 is available on the system

### Issue: "ModuleNotFoundError"
- Verify the virtual environment is activated
- Install the missing package: `pip install <package_name>`

### Issue: "Permission denied" when installing packages
- Check file permissions on the `tf_env` directory
- Try using `pip install --user` (not recommended for virtual environments)

### Issue: Virtual environment not activating
- Verify the path: `ls -la tf_env/bin/activate`
- Check shell compatibility (bash vs zsh vs fish)

## Additional Resources

- For detailed project structure and implementation, see the main project `README.md` in the project root
- For Part 1 specific documentation, see `docs/part1/README.md`
- For tutorial exercises, see `tutorial/part1/1_warmup/README.md`

## Contributing

When adding new documentation:
- Place figures in appropriate subdirectories under `part1/` or `part2/`
- Update relevant README files
- Add captions to `captions.md` files
- Keep LaTeX files in the root `docs/` directory

