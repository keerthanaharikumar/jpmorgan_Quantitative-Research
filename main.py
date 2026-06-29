import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns

data=pd.read_csv('Nat_Gas.csv')
data['Dates'] = pd.to_datetime(data['Dates'],format='%m/%d/%y')
data['month'] = data['Dates'].dt.month
data['year'] = data['Dates'].dt.year



X=data[['year','month']]
y=data['Prices']

model=LinearRegression().fit(X,y)

def get_date(date):
    date=pd.to_datetime(date,format='%m/%d/%y')
    month=date.month
    year=date.year
    x = pd.DataFrame([[year, month]], columns=['year', 'month'])
    predicted=model.predict(x)
    # true = data.loc[data['Dates'] == date, 'Prices']
    print('predicted=',predicted)



# plt.figure()
# plt.plot(data['Dates'], data['Prices'])
# plt.title('Trend over time')
# plt.xlabel('Date')
# plt.ylabel('Price')
# plt.show()

# plt.figure()
# sns.boxplot(x=data['month'], y=data['Prices'])
# plt.title('Seasonal Trend')
# plt.xlabel('Month')
# plt.ylabel('Price')
# plt.show()


def new_year():
    df = pd.DataFrame()
    df['new_dates']=pd.date_range(start='2024-10-01', end='2025-09-30', freq='ME')
    # df['new_dates'] = pd.to_datetime(df['new_dates'],format='%m/%d/%y')
    df['month'] = df['new_dates'].dt.month
    df['year'] = df['new_dates'].dt.year

    x_new=df[['year','month']]
    df['new_year_predictions']=model.predict(x_new)
    print(df.head())

    plt.figure()
    plt.plot(df['new_dates'], df['new_year_predictions'])
    plt.title('Extrapolated Prices (Oct 2024 - Sep 2025)')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.show()


def get_date_sine(d):
    start_date = data['Dates'].min()
    data['days'] = (data['Dates'] - start_date).dt.days
    X = data[['days']]
    y = data['Prices']
    m= LinearRegression().fit(X, y)
    data['trend'] = m.predict(X)
    data['residuals'] = data['Prices'] - data['trend']

    sin_time = np.sin(data['days'] * 2 * np.pi / 365)
    cos_time = np.cos(data['days'] * 2 * np.pi / 365)

    slope1 = np.sum(data['residuals'] * sin_time) / np.sum(sin_time ** 2)
    slope2 = np.sum(data['residuals'] * cos_time) / np.sum(cos_time ** 2)

    amplitude = np.sqrt(slope1**2 + slope2**2)
    shift = np.arctan2(slope2, slope1)

    date = pd.to_datetime(d, format='%m/%d/%y')
    days = (date - start_date).days
    trend = m.predict(pd.DataFrame([[days]], columns=['days']))[0]
    predicted = trend + amplitude * np.sin(days * 2 * np.pi / 365 + shift)
    # print('predicted (with seasonality)=', predicted)

    # data['fitted'] = data['trend'] + amplitude * np.sin(data['days'] * 2 * np.pi / 365 + shift)
    # plt.figure()
    # plt.plot(data['Dates'], data['Prices'], label='Actual')
    # plt.plot(data['Dates'], data['fitted'], label='Sine fit')
    # plt.title('Trend over time (with seasonality)')
    # plt.xlabel('Date')
    # plt.ylabel('Price')
    # plt.legend()
    # plt.show()
   
    return(predicted)

if __name__ == "__main__":
    date = input("Enter a date (MM/DD/YY): ").strip()
    # get_date(date)
    # new_year()

    d=input("Enter a date (MM/DD/YY),this time to account for seasonality: ").strip()
    get_date_sine(d)