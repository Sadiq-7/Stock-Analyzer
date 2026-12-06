import os
import sys
import urllib.request
import urllib.parse
import json
import pandas as pd

CSV_PATH = os.path.join('data', 'clean_stocks_comparison.csv')
OUT_PATH = 'tejhq_yahoo_comparison_report.csv'
START = '2011-05-01'
END = '2021-05-01'

# Representative stocks first; after this sample passes, the same method can be expanded to all 46.
# Historical aliases are included where needed.
SYMBOLS = {
    'RELIANCE': [('RELIANCE', START, END)],
    'INFY': [('INFOSYSTCH', START, '2011-06-28'), ('INFY', '2011-06-29', END)],
    'UPL': [('UNIPHOS', START, '2013-10-22'), ('UPL', '2013-10-23', END)],
    'VEDL': [('SESAGOA', START, '2013-10-03'), ('SSLT', '2013-10-04', '2015-05-06'), ('VEDL', '2015-05-07', END)],
    'ADANIPORTS': [('MUNDRAPORT', START, '2012-01-16'), ('ADANIPORTS', '2012-01-17', END)],
    'HEROMOTOCO': [('HEROHONDA', START, '2011-08-05'), ('HEROMOTOCO', '2011-08-08', END)],
    'MM': [('M&M', START, END)],
}


def fetch(symbol, start, end, endpoint, key=None):
    encoded = urllib.parse.quote(symbol, safe='')
    url = f'https://api.tejhq.dev/v1/{endpoint}/nse/{encoded}?from={start}&to={end}'
    headers = {'User-Agent': 'Stock-Analyzer/1.0'}
    if endpoint == 'adjusted':
        if not key:
            raise RuntimeError('TEJHQ_API_KEY is not set in this PowerShell session.')
        headers['Authorization'] = f'Bearer {key}'
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=90) as response:
        payload = json.loads(response.read().decode('utf-8'))
    return payload.get('data', [])


def main():
    if not os.path.exists(CSV_PATH):
        print(f'CSV not found: {CSV_PATH}')
        print('Copy clean_stocks_comparison.csv into the project data folder first.')
        sys.exit(1)

    key = os.environ.get('TEJHQ_API_KEY')
    if not key:
        print('TEJHQ_API_KEY is missing. Set it in PowerShell, then run this script.')
        sys.exit(1)

    old = pd.read_csv(CSV_PATH)
    old['Date'] = pd.to_datetime(old['Date']).dt.strftime('%Y-%m-%d')
    reports = []

    for stock, segments in SYMBOLS.items():
        old_stock = old[old['Stock'].astype(str).str.upper() == stock].copy()
        if old_stock.empty:
            reports.append({'Stock': stock, 'Status': 'NOT IN CSV'})
            continue

        fetched = []
        errors = []
        for ticker, start, end in segments:
            try:
                rows = fetch(ticker, start, end, 'adjusted', key)
                for row in rows:
                    row['_ticker'] = ticker
                fetched.extend(rows)
            except Exception as exc:
                errors.append(f'{ticker}: {exc}')

        if not fetched:
            reports.append({'Stock': stock, 'Status': 'API FETCH FAILED', 'Errors': ' | '.join(errors)})
            continue

        new = pd.DataFrame(fetched)
        new['date'] = pd.to_datetime(new['date']).dt.strftime('%Y-%m-%d')
        new = new.drop_duplicates(subset=['date'], keep='last')
        merged = old_stock.merge(new, left_on='Date', right_on='date', how='inner', suffixes=('_old', '_tej'))
        if merged.empty:
            reports.append({'Stock': stock, 'Status': 'NO OVERLAPPING DATES', 'TejHQ_rows': len(new)})
            continue

        comparisons = {}
        pairs = [('Open', 'open'), ('High', 'high'), ('Low', 'low'), ('Close', 'close'), ('Volume', 'volume'), ('AdjClose', 'adj_close')]
        for old_col, new_col in pairs:
            a = pd.to_numeric(merged[old_col], errors='coerce')
            b = pd.to_numeric(merged[new_col], errors='coerce')
            diff = (a - b).abs()
            comparisons[f'{old_col}_MAE'] = diff.mean()
            comparisons[f'{old_col}_MaxAbsDiff'] = diff.max()
            comparisons[f'{old_col}_Within1pct'] = ((diff / b.abs().replace(0, pd.NA)) <= 0.01).mean() * 100

        # Existing adj_factor is the reciprocal convention of TejHQ's cumulative factor in the sample checked.
        old_factor = pd.to_numeric(merged['adj_factor'], errors='coerce')
        tej_factor = pd.to_numeric(merged['adj_factor_cumulative'], errors='coerce')
        factor_product = old_factor * tej_factor

        reports.append({
            'Stock': stock,
            'Status': 'COMPARED',
            'Old_rows': len(old_stock),
            'TejHQ_rows': len(new),
            'Common_dates': len(merged),
            'Old_first_date': old_stock['Date'].min(),
            'Old_last_date': old_stock['Date'].max(),
            'TejHQ_first_date': new['date'].min(),
            'TejHQ_last_date': new['date'].max(),
            'AdjFactor_product_mean': factor_product.mean(),
            'AdjFactor_product_max_abs_error_from_1': (factor_product - 1).abs().max(),
            **comparisons,
            'Errors': ' | '.join(errors)
        })
        print(f"Finished {stock}: {len(merged)} common dates")

    report = pd.DataFrame(reports)
    report.to_csv(OUT_PATH, index=False)
    print('\nSaved comparison report:', OUT_PATH)
    print(report[['Stock', 'Status', 'Old_rows', 'TejHQ_rows', 'Common_dates']].to_string(index=False))
    print('\nNote: this is a diagnostic comparison, not proof of data licensing or exact equivalence.')


if __name__ == '__main__':
    main()
