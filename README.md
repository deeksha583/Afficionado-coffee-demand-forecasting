# Afficionado-coffee-demand-forecasting
End-to-end retail demand forecasting and peak-hour prediction for Afficionado Coffee Roasters across NYC stores. Built with Python, SARIMA, and XGBoost (6.77% MAPE, >93% peak capture rate) plus an interactive dashboard for inventory and barista scheduling.


#**Data-Driven Forecasting & Peak Demand Prediction for Afficionado Coffee Roasters**

**1. Introduction**

Coffee demand is highly variable. Morning demand can be extremely high and midday demand is also highly variable which in turn affects different stores in a city differently. Retailers can face costly stock wastage issues if they forecast too high a level of demand, especially for both food and fresh drip coffee. Conversely, too low Demand Prediction can negatively affect customer experience and result in extensive waiting lines. This can also lead to lost sales. Prior to implementing data analytics, Afficionado Coffee Roasters’ demand predictions were basic and informed by historical data and therefore the company was susceptible to peak demand. Here a machine learning-based time series forecasting technique has been applied to provide insights into:
- Hour and daily sales forecasts for each store
- Identifying key ‘peak demand’ hours for each store.
- Estimation of uncertainties so that staffing and stock can be effectively managed.

**2. Objective**

Despite Afficionado Coffee Roasters having access to detailed sales data for their three New York City locations (Astoria, Hell’s Kitchen and Lower Manhattan), previously the company had no analytical Demand Prediction process and did not measure associated uncertainty. As a result, store management had been unable to effectively anticipate demand and had adopted a one-size-fits-all management style. Moreover, methods were not optimized to address heightened demand periods. Key aims are therefore:
•	Sales Forecasting
•	To produce hourly and daily sales forecasts for individual stores.
•	Revenue & Product Insights
•	To analyze and forecast future revenue and demand for products.
•	Demand & Risk
•	To recognize future peak demand periods and utilize associated confidence intervals to inform management.

**3. Data & Analysis**

Analysis was undertaken on store sales data for the year 2025 comprising of 149,116 sales, for a total revenue of $698,812.33 and total stock sold of 214,470. Analysis has shown variation in sales success for different stores:
Hell’s Kitchen (store 8) – revenue of $236,511.17, 50,735 sales (71,737 stock sold) giving an average sale value of $4.66.
Astoria (store 3) – revenue of $232,243.91, 50,599 sales (70,991 stock sold) giving an average sale value of $4.59.
Lower Manhattan (store 5) – revenue of $230,057.25, 47,782 sales (71,742 stock sold) giving an average sale value of $4.81. Here, average sale value is greatest, suggesting that premium espresso coffee is particularly popular.

### Store Performance

![Total Revenue by Store](https://raw.githubusercontent.com/deeksha583/Afficionado-coffee-demand-forecasting/main/outputs/figures/store_revenue.png)

Significant morning demand occurs between 8:00 and 11:00. This period constitutes around 36% of total store sales. Analysis of hourly peak demand further emphasizes key peak periods for all stores:

### Peak Hour Demand Results (7:00 AM – 11:00 AM)

| Time Interval | Total Revenue ($) | Transaction Volume | Total Units Sold |
| :--- | :---: | :---: | :---: |
| 07:00 AM (Early Surge) | $63,526.47 | 13,428 | 19,449 |
| 08:00 AM | $82,699.87 | 17,654 | 25,197 |
| 09:00 AM | $85,169.53 | 17,764 | 25,370 |
| 10:00 AM (Peak Surge) | $88,673.39 | 18,545 | 26,713 |
| 11:00 AM (Post-Peak Drop) | $46,319.14 | 9,766 | 14,035 |

### Hourly Transactions

![Hourly Transactions](https://raw.githubusercontent.com/deeksha583/Afficionado-coffee-demand-forecasting/main/outputs/figures/hourly_transactions.png)

Different products contribute differently to store sales and stock flow. Coffee was the most successful product category with a revenue of $269,952.45 (38.63%) and 89,250 stock sold. This was predominantly due to sales of Barista Espresso and Gourmet Brewed Coffee. Tea followed, with revenue of $196,405.95 (28.11%) and 69,737 stock sold. Again, this was primarily due to sales of Brewed Chai Tea. Bakery and Drinking Chocolate then contributed $82,315.64 (11.78%) and $72,416.00 (10.36%) respectively, with 23,214 and 17,457 stock sold. Finally, Coffee Beans had a revenue of $40,085.25 (5.74%) with 1,828 stocks sold.

### Product Category Breakdown

![Category Revenue](https://raw.githubusercontent.com/deeksha583/Afficionado-coffee-demand-forecasting/main/outputs/figures/category_revenue.png)

**4. Time Series Development and Feature Generation**

Sales data was converted to store hourly data and 0 values were introduced for off-hours. Features were developed to aid Demand Prediction. These comprised lag features for t-1 (sales from the preceding hour), t-24 (sales from the same hour the previous day) and t-168 (sales from the same hour last week). Furthermore, 3- and 7-hour moving averages and moving standard deviations were also analyzed. Time was also encoded using sine and cosine functions of the hour (hour sin, hour cos) to allow for continuous time representation. Store and product dummy encoding was used to encode categorical information.

**5. Modelling and Uncertainty Estimation**

A time ordered train/test method was used to train models. An 80% train and 20% test forward chaining approach was implemented for each store. Models analyzed for comparison included Naive, Exponential Smoothing (Holt-Winters), SARIMA and XGBoost Gradient Boosting.
The XGBoost Regressor produced the most accurate results for all stores. It had a Mean Absolute Error (MAE) of 207.23, Root Mean Squared Error (RMSE) of 280.67 and Mean Absolute Percentage Error (MAPE) of 6.77%. Furthermore, peak demand was successfully recognized with over 93% accuracy within the key morning peak period of 8:00-11:00. 95% Prediction Intervals (denoting a ±15% confidence range) were also produced to represent both favorable and unfavorable demand situations. The upper interval is utilized to appropriately staff stores during peak periods so as to avoid long queues. Likewise, the lower interval is used to determine optimal stock levels for food items, so as to limit food wastage.

### Forecast & 95% Prediction Intervals

![Forecast and Prediction Intervals](https://raw.githubusercontent.com/deeksha583/Afficionado-coffee-demand-forecasting/main/outputs/figures/forecast_intervals.png)

**6. Management Recommendations and Conclusion**

Adopting a data analytical approach in place of a more instinctive one allows Afficionado Coffee Roasters to implement effective new methods of:
1.	Staff Management
Ensure that store staff commences work in line with the 8:00-10:00 morning peak period. This will enable labour expenditure to be reduced during off-peak times and avoid staff shortages during peak times.
2.	Store Specific Stock Control
Determine store specific stock ordering for both bakery and Coffee Beans. For example, increase availability of premium espresso coffee at Lower Manhattan to match increased sales success for this store.
3.	Food Wastage and Profitability
Utilizing the lower end of the prediction interval for food items is estimated to reduce food wastage by 15-20%. Customer satisfaction can simultaneously be maintained at high levels during peak periods.

**References**

•	Box, George E. P., et al. Time Series Analysis: Forecasting and Control. 5th ed., Wiley, 2015.
•	Chen, Tianqi, and Carlos Guestrin. “XGBoost: A Scalable Tree Boosting System.” Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016, pp. 785-794.
•	Hyndman, Rob J., and George Athanasopoulos. Forecasting: Principles and Practice. 3rd ed., OTexts, 2021.
