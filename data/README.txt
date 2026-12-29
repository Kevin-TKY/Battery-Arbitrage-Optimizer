ECE 4800/5280 battery scheduling project, original course data.
initial_history.csv: 7 days (2023-12-25 to 2023-12-31), 168 hourly rows.
training_data.csv: 366 days (2024-01-01 to 2024-12-31), 8,784 hourly rows.
Hours are 1..24, weekdays are 1=Sunday through 7=Saturday.
Each prediction uses only the current forecast and the seven preceding days.
Run python scripts/reproduce.py check to verify the original data and model recipes.
