#!/bin/bash

echo "Running Faithfulness Detection Pipeline..."

echo "Installing required packages..."
pip install -r requirements.txt

echo "Launching the app..."
streamlit run app.py
