# AgriPredict V3.3
Main model: AgriPredict_V3_Pakistan_Districts.ipynb. Forecasts unchanged from V3.2.
Previous years viewer displays observed district data independently of forecast coverage.
Waterlogging: user-entered loss per day times duration, capped at 100%; growth stage advisory. No fitted district coefficients.
Temperature: positive warming relative to reference climate; default global sensitivities wheat 6%, maize 7.4%, rice 3.2% per °C (Zhao et al. 2017 https://www.giss.nasa.gov/pubs/abs/zh09200d.html); other crops require user assumptions. Not absolute temperature or district calibration.
Combined stress uses multiplicative retained fractions; unknown inputs omitted. Waterlogging research: https://pmc.ncbi.nlm.nih.gov/articles/PMC7933672/.
Upload app.py, public folder, notebook, README_V3.md. Keep existing data and deployment configuration.
