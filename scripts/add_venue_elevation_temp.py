"""Add elevation and average April-September temperature to data/mlb_venues_2023_2025.csv.

Both come from Open-Meteo (https://open-meteo.com), looked up at each park's coordinates:

- Elevation (ft): terrain elevation from Open-Meteo's elevation API (90 m DEM).
- Avg Temp Apr-Sep (F): mean of the daily mean 2 m temperature, April 1 - September 30,
  over the seasons in that row's `Seasons` column (e.g. 2023-2025, or 2025 only).
  Taken from Open-Meteo's historical weather archive (ERA5 reanalysis).

Fixed domes are left blank for temperature, like the humidity column; the analysis
notebook fills them with an indoor value. Retractable roofs keep the outdoor value.

Run from the repo root:  python scripts/add_venue_elevation_temp.py
"""
import json
import time
import urllib.request

import pandas as pd

VENUES_CSV = 'data/mlb_venues_2023_2025.csv'
ELEV_COL = 'Elevation (ft)'
TEMP_COL = 'Avg Temp Apr-Sep (F)'
FT_PER_M = 3.28084

# (latitude, longitude) of each park, keyed on `Venue Name` in the venues CSV.
COORDS = {
    'Chase Field': (33.4455, -112.0667),
    'Truist Park': (33.8908, -84.4678),
    'Oriole Park at Camden Yards': (39.2839, -76.6217),
    'Fenway Park': (42.3467, -71.0972),
    'Wrigley Field': (41.9484, -87.6553),
    'Rate Field': (41.8299, -87.6338),
    'Great American Ball Park': (39.0975, -84.5066),
    'Progressive Field': (41.4962, -81.6852),
    'Coors Field': (39.7559, -104.9942),
    'Comerica Park': (42.3390, -83.0485),
    'Daikin Park': (29.7573, -95.3555),
    'Kauffman Stadium': (39.0517, -94.4803),
    'Angel Stadium': (33.8003, -117.8827),
    'Dodger Stadium': (34.0739, -118.2400),
    'loanDepot park': (25.7781, -80.2197),
    'American Family Field': (43.0280, -87.9712),
    'Target Field': (44.9817, -93.2776),
    'Citi Field': (40.7571, -73.8458),
    'Yankee Stadium': (40.8296, -73.9262),
    'Oakland Coliseum': (37.7516, -122.2005),
    'Sutter Health Park': (38.5804, -121.5136),
    'Citizens Bank Park': (39.9061, -75.1665),
    'PNC Park': (40.4469, -80.0057),
    'Petco Park': (32.7076, -117.1570),
    'Oracle Park': (37.7786, -122.3893),
    'T-Mobile Park': (47.5914, -122.3325),
    'Busch Stadium': (38.6226, -90.1928),
    'Tropicana Field': (27.7682, -82.6534),
    'George M. Steinbrenner Field': (27.9803, -82.5067),
    'Globe Life Field': (32.7473, -97.0847),
    'Rogers Centre': (43.6414, -79.3894),
    'Nationals Park': (38.8730, -77.0074),
    'London Stadium': (51.5386, -0.0166),
    'Estadio Alfredo Harp Helu': (19.4040, -99.0870),
    'Gocheok Sky Dome': (37.4982, 126.8671),
    'Tokyo Dome': (35.7056, 139.7519),
    'Rickwood Field': (33.5025, -86.8561),
    'Historic Bowman Field': (41.2427, -77.0469),
    'Bristol Motor Speedway': (36.5157, -82.2570),
}


def get_json(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return json.load(resp)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def elevation_ft(lat, lon):
    url = 'https://api.open-meteo.com/v1/elevation?latitude={}&longitude={}'.format(lat, lon)
    return get_json(url)['elevation'][0] * FT_PER_M


def season_list(s):
    """'2023-2025' -> [2023, 2024, 2025]; '2025' -> [2025]."""
    parts = s.split('-')
    return list(range(int(parts[0]), int(parts[-1]) + 1))


def avg_temp_apr_sep(lat, lon, seasons):
    """Mean daily mean temperature (F), April-September of the given seasons."""
    url = ('https://archive-api.open-meteo.com/v1/archive?latitude={}&longitude={}'
           '&start_date={}-04-01&end_date={}-09-30&daily=temperature_2m_mean'
           '&temperature_unit=fahrenheit&timezone=auto').format(lat, lon, min(seasons), max(seasons))
    daily = pd.DataFrame(get_json(url)['daily'])
    daily['time'] = pd.to_datetime(daily['time'])
    keep = daily['time'].dt.year.isin(seasons) & daily['time'].dt.month.between(4, 9)
    return daily.loc[keep, 'temperature_2m_mean'].mean()


def main():
    venues = pd.read_csv(VENUES_CSV)

    missing = set(venues['Venue Name']) - set(COORDS)
    if missing:
        raise SystemExit('No coordinates for: ' + ', '.join(sorted(missing)))

    elev, temp = [], []
    for _, row in venues.iterrows():
        lat, lon = COORDS[row['Venue Name']]
        elev.append(round(elevation_ft(lat, lon)))
        if row['Roof Type'] == 'Fixed dome':
            temp.append(float('nan'))
        else:
            temp.append(round(avg_temp_apr_sep(lat, lon, season_list(row['Seasons'])), 1))
        print('{:<30} {:<10} {:>6} ft {:>6} F'.format(row['Venue Name'][:30], row['Seasons'],
                                                     elev[-1], temp[-1]))

    # Place the new columns right after humidity; replace them if the script is re-run.
    venues = venues.drop(columns=[ELEV_COL, TEMP_COL], errors='ignore')
    at = venues.columns.get_loc('Avg Humidity Apr-Sep (%)') + 1
    venues.insert(at, ELEV_COL, elev)
    venues.insert(at + 1, TEMP_COL, temp)
    venues.to_csv(VENUES_CSV, index=False)
    print('Wrote', VENUES_CSV)


if __name__ == '__main__':
    main()
