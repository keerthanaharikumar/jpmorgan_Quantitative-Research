from main import get_date_sine
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns




def price_contract(injection_dates, withdrawal_dates, injection_rate, withdrawal_rate, max_volume, storage_cost, injection_withdrawal_cost):

    money_out=0
    current_volume = 0
    money_in=0
    for in_date in injection_dates:
        in_price=get_date_sine(in_date)
        money_out+=in_price*injection_rate
        current_volume += injection_rate
        if current_volume > max_volume:
            print("Warning: exceeds max storage!")
    
    for out_date in withdrawal_dates:
        out_price=get_date_sine(out_date)
        money_in+=out_price*withdrawal_rate
    
    earliest = min(pd.to_datetime(injection_dates, format='%m/%d/%y'))
    latest = max(pd.to_datetime(withdrawal_dates, format='%m/%d/%y'))
    stored_months = (latest.year - earliest.year) * 12 + (latest.month - earliest.month)

    cost_storage=storage_cost*stored_months

    total_in_out=len(injection_dates)+len(withdrawal_dates)
    cost_in_out =total_in_out * injection_withdrawal_cost
    profit=money_in-money_out-cost_storage-cost_in_out
    return profit



if __name__ == "__main__":
    injection_dates = [d.strip() for d in input("Enter injection dates (MM/DD/YY), comma separated: ").split(",")]
    withdrawal_dates = [d.strip() for d in input("Enter withdrawal dates (MM/DD/YY), comma separated: ").split(",")]
    injection_rate=float(input("Enter the injection_rate: "))
    withdrawal_rate=float(input("Enter the withdrawal_rate: "))
    max_volume=float(input("Enter the max_volume: "))
    storage_cost=float(input("Enter the storage_cost: "))
    injection_withdrawal_cost=float(input("Enter the injection_withdrawal_cost: "))
   

    result=price_contract(injection_dates, withdrawal_dates, injection_rate, withdrawal_rate, max_volume, storage_cost, injection_withdrawal_cost)
    print("Contract value: ", result)

