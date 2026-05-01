# TMM Modelling of DFB and Aperiodic Gratings

## Introduction
This repository contains Python scripts used for the final-year project on TMM modelling of DFB and aperiodic grating structures.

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
