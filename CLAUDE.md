# Project: ML Drift Monitoring System

## Goal
Monitor a deployed ML model for data drift and concept drift over time; detect, alert, and visualize degradation.

## Stack
Python 3.12, scikit-learn (the monitored model), Evidently (drift detection), pandas, Streamlit (dashboard).

## Conventions
- Simulate realistic drift so the system has something to detect.
- Separate "reference" data (training distribution) from "current" incoming batches.
- The README must explain drift clearly for a non-expert.

## Commands
- Install: pip install -r requirements.txt
- Run dashboard: streamlit run dashboard/app.py
