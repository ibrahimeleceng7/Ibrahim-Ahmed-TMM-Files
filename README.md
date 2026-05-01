# TMM Modelling of DFB and Aperiodic Gratings

## Introduction
This repository contains Python scripts used for the final-year project on TMM modelling of DFB and aperiodic grating structures.

## Files
- uniform_reflectivity.py: reflectivity–wavelength plot for the uniform DFB grating.
- single_defect_reflectivity.py: reflectivity–wavelength plot for the single-defect DFB grating.
- aperiodic_50_reflectivity.py: reflectivity–wavelength plot for the 50-period aperiodic DFB grating.
- uniform_gain_frequency.py: gain–frequency contour plot for the uniform DFB grating.
- single_defect_gain_frequency.py: gain–frequency contour plot for the single-defect DFB grating.
- aperiodic_50_gain_frequency.py: gain–frequency contour plot for the 50-period aperiodic DFB grating.
- aperiodic_177_reflectivity.py: reflectivity–frequency plot for the 177-period aperiodic DFB grating.
- aperiodic_177_gain_frequency.py: gain–frequency contour plot for the 177-period aperiodic DFB grating.
- aperiodic_177_kappa_frequency.py: coupling-strength–frequency contour plot for the 177-period aperiodic DFB grating.

## Requirements
Python 3.x
NumPy
Matplotlib

## How to run
Install the required packages:
pip install numpy matplotlib

Run a script using:
python uniform_reflectivity.py

## Technical details
The scripts implement a one-dimensional TMM model. Each grating is represented as a sequence of layers with defined refractive indices and thicknesses. The reflectivity is calculated from the complex reflection coefficient.

## Known issues and future improvements
The scripts are separate rather than fully modular. Future work could combine them into one reusable program with user-defined grating sequences and automatic export of mode positions.
