

This project builds a real physics N-body by generating data using a hypercube model with Jax-native simulation and leapfrog integration to move system through time and compute statistics. Then build an emulator using neural network to train and predict simulation outputs. The results are then evaluated using an inference surrogate model. The aim of this project is to turn a slow star cluster simulation into a fast machine-learning model then use a fast model to recover original physical conditions that produced the cluster. 

Technical skills : JAX, leapfrog integration, Equinox, Optax, and NumPyro, inference with Markov Chain Monte Carlo (MCMC). 


The following packages were used, refer to environment.yml for sepcific versions: 
```
python
jax 
jaxlib
matplotlib
pandas
scikit-learn
scipy
optax 
numpyro
corner
```

To start 

1. Building real N-body simulator and check conservation of energy. This produces a plot (in figures) and prints results of diagnostics. The expected results is to see initial and final energies be similar and the energy drift stays bounded (mean and max are not more than 2 decimal places away). The force difference should be ~ 1e-15.
```
python run.py cluster_energy
```
2. Use simulator to make data using initial conditions generated. Note that this uses unitless parameters and internally converts producing a table with both parameters. Note, this takes system memory to run especially with higher number of simulations, lower dt, or bigger time steps. The specified parameters should finish in less than 1 hour. 
```
python run.py make_data
```
3. Produce figures with summary statistics of the generated data. Expected results is to see the statistics stay within bounds and are not sparse. 
```
python run.py make-figures
```
4. Train a Neural Network (NN) emulator on the produced data. This trains NN, and produces and saves statistics and model: 
Baseline comparison -- you expect to see the NN out performs the other baseline methods.
Validation Accuracy and calibration, likelihood widths stats that are printed and saved to use for inference. Expect to see r^2 values to be close to 1 for all stats. 
```
python run.py train_emulator
```
5. Evaluate the NN on test data and generate plots. Prints out statistics for all models on all 3 parameters, epistemic and aleatoric variance fractions and 95% coverage. 

```
python run.py emulator_test
``` 
6. Runs the inference posterior model to find which observables agree most with the produced predictions. Will print out distribution statistics for generated observables, true parameter values, posterior mean and percentiles and produce a corner plot for one chosen sample.  
```
python run.py run_inference
```

To test the leapfrog integration, run the following command to test if the integration method keeps energy drift less than 1e-3.
```
python run.py test
```