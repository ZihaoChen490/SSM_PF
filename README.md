# Documentation Directory

State Space Models (SSMs) have evolved over time, becoming a cornerstone in many areas of machine learning and signal processing, particularly in the analysis and prediction of time-series data. From the early classical Kalman Filter (KF) to modern deep neural networks (DNN) variants, SSMs have undergone significant advancements, including the development of particle filtering techniques and the introduction of neural-based state space models.

The Kalman Filter (KF), introduced by Kalman, represents the classical solution to linear state space models, providing optimal estimation of the hidden state based on noisy observations. KF's foundation lies in the recursive nature of its equations, where the prediction and update steps are computed efficiently at each time step. The KF operates under the assumption of Gaussian noise for both state transitions and observations, yielding optimal linear estimates. Its widespread application spans fields such as control systems, signal processing, and robotics.

This project implements a comprehensive pipeline from classical filtering (KF, EKF, UKF, PF) to particle flows (EDH, LEDH, KPFF, SPF) and differentiable particle filtering (DPF, OT-Sinkhorn, PF-PF).

## Environment Setup

This project uses a Python virtual environment named `tf_env` located at the project root (Python 3.10.16).

### Creating a Fresh Virtual Environment (Optional)

```bash
python3.10 -m venv tf_env
source tf_env/bin/activate
pip install --upgrade pip
# Then install required packages as listed above
```

### Installing Packages

```bash
# Activate the environment first
source tf_env/bin/activate

# Upgrade pip (recommended)
pip install --upgrade pip

# Install core packages
pip install numpy scipy matplotlib seaborn
pip install tensorflow tensorflow-probability
pip install jupyter tqdm ipython

# For FilterFlow (external dependency)
pip install absl-py dm-sonnet gast==0.3.3 graphs sonnet tensorflow_estimator
```

## References


**[Daum(10)]** Daum, Fred, Jim Huang, and Arjang Noushin. "Exact particle flow for nonlinear filters." Signal processing, sensor fusion, and target recognition XIX. Vol. 7697. SPIE, 2010.

**[Daum(11)]** Daum, Fred, and Jim Huang. "Particle degeneracy: root cause and solution." Signal Processing, Sensor Fusion, and Target Recognition XX. Vol. 8050. SPIE, 2011.

**[Li(17)]** Li, Yunpeng, and Mark Coates. "Particle filtering with invertible particle flow." IEEE Transactions on Signal Processing 65.15 (2017): 4102-4116.

**[Hu(21)]** Hu, Chih‐Chi, and Peter Jan Van Leeuwen. "A particle flow filter for high‐dimensional system applications." Quarterly Journal of the Royal Meteorological Society 147.737 (2021): 2352-2374.

**[Dai(21)]** Dai, Liyi, and Fred Daum. "A new parameterized family of stochastic particle flow filters." arXiv preprint arXiv:2103.09676 (2021).
