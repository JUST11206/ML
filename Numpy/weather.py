"""
Weather Data Analysis using NumPy
----------------------------------
Analyzes daily temperature data and prints a weather report.
"""

import numpy as np

# Sample Temperature Data (30 days)
temps = [
    32, 31, 30, 29, 33,
    34, 35, 36, 37, 36,
    35, 34, 33, 32, 31,
    30, 29, 28, 29, 30,
    31, 32, 33, 34, 35,
    36, 37, 38, 39, 40
]

# Convert to NumPy array
temp_array = np.array(temps)

# --- Basic Statistics ---
average_temp = np.mean(temp_array) #This is a mean() for calculate mean/average 
highest_temp = np.max(temp_array) #its find a max value
lowest_temp = np.min(temp_array) #its find a min value
total_temp = np.sum(temp_array) #its return sum of array 
median_temp = np.median(temp_array) #?
std_dev = np.std(temp_array) #?

# --- Hottest / Coldest Day (1-indexed) ---
hottest_day = np.argmax(temp_array) + 1
coldest_day = np.argmin(temp_array) + 1

# --- Boolean Indexing for Hot/Cold Days ---
hot_days = temp_array[temp_array > 35]
cold_days = temp_array[temp_array < 30]

# --- Weekly Average Temperature (Array Slicing) ---
# Split into chunks of 7 days each
weekly_averages = []
for i in range(0, len(temp_array), 7):
    week_slice = temp_array[i:i + 7]
    weekly_averages.append(np.mean(week_slice))


def print_report():
    print("=" * 38)
    print("           WEATHER REPORT")
    print("=" * 38)
    print(f"Average Temperature : {average_temp:.1f}°C")
    print(f"Highest Temperature : {highest_temp}°C")
    print(f"Lowest Temperature  : {lowest_temp}°C")
    print(f"Hottest Day         : Day {hottest_day}")
    print(f"Coldest Day         : Day {coldest_day}")
    print(f"Total Temperature   : {total_temp}")
    print(f"Hot Days (>35°C)    : {len(hot_days)}")
    print(f"Cold Days (<30°C)   : {len(cold_days)}")
    print(f"Median Temperature  : {median_temp:.1f}°C")
    print(f"Standard Deviation  : {std_dev:.1f}")
    print("=" * 38)
    print("\nWeekly Average Temperatures:")
    for idx, avg in enumerate(weekly_averages, start=1):
        print(f"  Week {idx}: {avg:.1f}°C")
    print("=" * 38)


if __name__ == "__main__":
    print_report()