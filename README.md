<p align="center">
<img src="./media/ventures_labs_logo.jpeg" width="100">
</p>

##### @Mikhail Galkin, 2025, _Data Science Assessment_
## Take-Home Work For Data Scientist Role at Ventures Lab.

[**GitHub Repo Link**](https://github.com/m-gal/mg-hw-ventureslab)

---
## Task 1. Describe the dataset, identify data quality issues and how you handled them.
### Quick data quality check:
With this custom function:
```
def df_get_glimpse(df, n_rows=4):
    """Returns a glimpse for related DF"""
    # Get first info about data set
    print(f"\nGET GLIMPSE: ---------------------------------------------------")
    print(f"Count of duplicated rows : {df.duplicated().sum()}")
    print(f"\n----DF: Information about:")
    display(df.info(verbose=True, show_counts=True, memory_usage=True))
    # Get NA's info
    print(f"\n----DF: %Missing data:")
    print(f"n#NA = {df.isna().sum().sum()}\n%NA = {df.isna().sum().sum()/df.size*100}")
    df_na = pd.concat(
        [df.isna().sum(), df.isna().sum() / len(df) * 100, df.notna().sum()],
        axis=1,
        keys=["# NA", "% NA", "# ~NA"],
    ).sort_values("% NA")
    display(df_na)
    print(f"\n----DF: Descriptive statistics:")
    display(df.describe(include="all", percentiles=[0.25, 0.5, 0.75, 0.99]).round(3).T)
    if n_rows is not None:
        print(f"\n----DF: Random {n_rows} rows:")
        display(df.sample(n=n_rows).T)
```
we got the first glimpse about data:
- Num of duplicated rows
- Data types
- Missing data info
- Descriptive statistics
- Some portion of random rows to see how it looks be loaded.

<p align="center">
<img src="./media/01_get_glimpse.png" width="100%">
<img src="./media/02_get_glimpse.png" width="100%">
</p>

<div style="page-break-before: always;"></div>
In the *Descriptive statistics* we can see that for the some numeric columns the
`max` is much more than `99% percentiles`. There are can be outliers.
Gonna check it additionally with the
[**Z-Score method**](https://medium.com/@akashsri306/detecting-anomalies-with-z-scores-a-practical-approach-2f9a0f27458d).\
** _Z-scores assume a normal distribution, which may not be in the case_.

<p align="center">
<img src="./media/normal_distribution_3.webp" width="50%">
</p>

We will use our function with `sigma = 3std` to find outliers
and save their indexes into `df_out` for later treatment (if it will be needed):
```
def outliers_get_zscores(df, cols_to_check=None, sigma=3):
    print(f"\nGet columns' outliers with {sigma}-sigma Z-score...")
    if cols_to_check is None:
        cols_to_check = df.select_dtypes(include=["float64", "int64"]).columns.tolist()
    else:
        cols_to_check = cols_to_check

    cols = []
    nums = []
    df_out = None
    for col in cols_to_check:
        mean = df[col].mean(skipna=True)
        std = df[col].std(skipna=True)
        z = np.abs(df[col] - mean) > (sigma * std)
        num_outs = z.sum()

        if num_outs > 0:
            prcnt = num_outs / df[col].count() * 100
            print(f"\t{col}: \t{num_outs} outliers - {prcnt:.4f}% of non-NA values.")
            # display(df.loc[z, col])
            cols.append(col)
            nums.append(num_outs)
            df_out = pd.concat([df_out, z], axis=1)
    # display(df_out.sum())
    return df_out
```
<p align="center">
<img src="./media/03_get_outliers.png" width="100%">
</p>

<div style="page-break-before: always;"></div>

### Probably data issues and handling strategy:
#### Common possible data issues:
---
- **Wrong values**: textual data in a categorical columns with 'numerical' type data like `'user_affiliate_id'` (or viseversa).
- **Negative values**: "money sense" columns that should be positive.
- **Outliers**: very high money amounts could represent "VIP" or some criminal or bot activity.
I would use the Z-Score method to identify these and treat them as separated specific players.
- **Logical inconsistency**: `'first_time_deposit'` might be TRUE (1) but without a deposit_amount. It could be eliminated with a rule where flags only trigger if the corresponding value is positive.
- **Missing values**: a player might have a deposit but no bets (NA) on a specific day (or vice versa). It would be treated as 0 to be mathematically consistent.
- **Date issues**:
    - Date format inconsistencies
    - Future dates
    - Missing date ranges.
- **Business rules**:
    - For example - some chronological issues like 'first deposit' before 'date_registration'.


#### Concrete data issues:
---
- **Wrong values**:
    - `'user_affiliate_id'` contains #3_408 non-ID values like `'Error, Token contains the affiliate ID  whom does not exist'`. Replaced to NA.
- **Negative values**:
    - `'money type'` columns contains #21 negative values. Switched to positive.
        ```
        'money' columns: # rows with negative values:
        deposit_amount        0
        withdraw_amount       0
        casino_bet_amount    14
        casino_win_amount     0
        sports_bet_amount     0
        sports_win_amount     7
        ```
- **Outliers**:
    - For the first approach will remaining as is. It might be real, but specific cases.
    More deeper and precise analysis is needed for these cases.
- **Logical consistency**:
    - `'money amount'` columns contains #6_307 NA corresponding to 'deposit_amount' >= 0. Replaced with 0.
        ```
        'money amount' columns: # NA rows with 'deposit_amount' >= 0:
        withdraw_amount         0
        casino_bet_amount    1107
        casino_win_amount     657
        sports_bet_amount    3640
        sports_win_amount     903
        ```
    - Check 'user_affiliate_id' & 'brand' consistency per 'user_id'.
    Each user owns only one 'user_affiliate_id' and only one 'brand'.\
    Not obligatory, but in this case that is true. It will help us for later aggregations.
    - Check 'new_registration' & 'first_time_deposit' consistency per 'user_id'.
    Its should only appear once per 'user_id'.
- **Missing values**:
    - After all we have missing only in `'user_affiliate_id'`. To keep categorical nature - replaced with "[unk]".
        ```
                            # NA	% NA	    # ~NA
        date	            0	    0.000000	373935
        brand	            0	    0.000000	373935
        user_id	            0	    0.000000	373935
        new_registration	0	    0.000000	373935
        first_time_deposit	0	    0.000000	373935
        deposit_amount	    0	    0.000000	373935
        withdraw_amount	    0	    0.000000	373935
        casino_bet_amount	0	    0.000000	373935
        casino_win_amount	0	    0.000000	373935
        sports_bet_amount	0	    0.000000	373935
        sports_win_amount	0	    0.000000	373935
        user_affiliate_id	149043	39.857997	224892
        ```

Eventually we build deep EDA report for cleaned (but not aggregated yet) data
using the [**pandas-profiling**](https://pypi.org/project/ydata-profiling/) package.\
_Could be found in the [./reports](./reports) folder._

<div style="page-break-before: always;"></div>
---
## Task 2. Perform an exploratory analysis to answer.
### Which metrics would you use to define a high-value player?
I'd define high-value players using a kind of **Multi-Metrics (dimensional) Approach**
or\and a kind of **Composite Score** built on these but weighted metrics.

**High-Value Player Metrics:**
1. **Lifetime Value (LTV) proxy metrics** : (see below green dots)
```
   - net_deposit_withdraw   = Total sum of Deposits - Total sum of Withdraws
   - net_bet_win_revenue    = (Total sum of Casino Bets + Total sum of Sports Bets) -
                                                    (Total sum of Casino Wins + Total sum of Sports Wins)
   - total_bet_win_ratio    = (Total sum of Casino Bets + Total sum of Sports Bets) /
                                                    (Total sum of Casino Wins + Total sum of Sports Wins)
```
2. **Activity metrics** : (red dots)
```
   - days_since_last_activity (or days_since_last_deposit)
   - days_active_ratio      = Days active count / Days since first date
   - deposit_act_freq       = Deposits count / Days since first date
   - total_bet_act_freq     = (Casino Bets count + Sports Bets count) / Days since first date
```
3. **Volume metrics** : (blue dots)
```
   - deposit_amount_avg     = Mean value of Deposits
   - deposit_amount_sum     = Total sum of Deposits
   - withdraw_amount_sum    = Total sum of Withdraws
   - total_bet_amount_sum   = (Total sum of Casino Bets + Total sum of Sports Bets)
```
4. **Engagement / Quality metrics** : (yellow dots)
```
   - net_revenue_deposit_ratio  = net_bet_win_revenue / Total sum of Deposits
   - casino_prefer_ratio        = Total sum of Casino Bets /
                                                    (Total sum of Casino Bets + Total sum of Sports Bets)
```

Applying aggregating by `["user_id", "brand", "user_affiliate_id"]` we
created a new dataframe with set of new calculated columns.\
_Random set of `'user_id'`_:

<p align="center">
<img src="./media/05_hi_value_player_metrics.png" width="90%">
</p>


<div style="page-break-before: always;"></div>

### Are there meaningful differences between brands or affiliates?
Let's take only meaningfull indicators:
```
'deposit_amount'
'withdraw_amount'
'net_deposit'       = deposit_amount  -  withdraw_amount
'net_income'        = (casino_bet_amount + sports_bet_amount) - (casino_win_amount + sports_win_amount)
```

<p align="center">
<img src="./media/02_brands-affiliates.png" width="100%">
</p>

```
Key Findings:

BRANDS:
- Number of brands: 3
- Statistical significance in Deposits: YES (p=0.0000)
- Statistical significance in Withdrawals: YES (p=0.0000)
- Statistical significance in Net Deposits: YES (p=0.0000)
- Statistical significance in Net Income: YES (p=0.0000)
- Most profitable brand: L
- Highest income ratio brand: J - 1.38%

AFFILIATES:
- Number of affiliates: 224
- Top affiliate by Transactions: '856' (61921 transactions)
- Top affiliate by Mean Net Income: '963' ( 1060.74)
- Affiliate concentration:
    Top 20 affiliates account for 90.1% of transactions
    and 92.1% of income.
```

---
## Task 3. Design a player segmentation.
### Features and Segmentation Algorithm selection:
For further players segmentation, to be consistent let's pick up the metrics suggested earlier as features
and add one new.\
This selection are based on common sense and [**RFM Approach (Recency, Frequency, Monetary)**](https://en.wikipedia.org/wiki/RFM_(market_research)).
```
Recency, Frequency, Monetary (RFM):
    days_active_ratio           = Days active count / Days span count*
    days_since_last_activity    = CURRENT_DATE** - Date with last activity
    deposit_act_freq            = Deposits count / Days span count
    total_bet_act_freq          = (Casino Bets count + Sports Bets count) / Days span count
    deposit_amount_sum          = Total sum of Deposits
    withdraw_amount_sum         = Total sum of Withdraws
    total_bet_amount_sum        = (Total sum of Casino Bets + Total sum of Sports Bets)
    net_deposit_withdraw        = Total sum of Deposits - Total sum of Withdraws
    net_bet_win_revenue         = total_bet_amount_sum - (Total sum of Casino Wins + Total sum of Sports Wins)

Life Stage & Behavior:
  * days_span_count (new)       = Days since first date (registration)
    deposit_amount_avg          = Mean value of Deposits
    casino_prefer_ratio         = Total sum of Casino Bets / (Total sum of Casino Bets + Total sum of Sports Bets)
    total_bet_win_ratio         = total_bet_amount_sum / (Total sum of Casino Wins + Total sum of Sports Wins)
    net_revenue_deposit_ratio   = net_bet_win_revenue / Total sum of Deposits

* Days span count = Days since first date (registration)
** Due the data are stale, we use CURRENT_DATE = "2024-06-01". This is max('date') + 2 months.
```
For the MVP clustering we wll use [**K-Means Algorithm**](https://towardsmachinelearning.org/k-means/).
This algorithm commonly used to segment customers based on purchasing behavior.
It's fast, scalable, easy to implement and good for large datasets with assuming well-separated clusters.
But it's sensitive to initialization, requires pre-specifying the number of clusters and may not perform well with non-spherical clusters.

With [**Elbow method**](https://en.wikipedia.org/wiki/Elbow_method_(clustering))
determine an optimal number of cluster.
And doing K-Means algorithm got the such segmentation.

<p align="center">
<img src="./media/06_cluster_elbow.png" width="90%"> <img src="./media/06_cluster_distribution.png" width="90%">
</p>


<div style="page-break-before: always;"></div>

Harnessing [**Dimensionality Reduction**](https://en.wikipedia.org/wiki/Dimensionality_reduction)
gives to us ability to see how these clusters can looks in 2Dim space.

<p align="center">
<img src="./media/06_cluster_pca.png" width="100%"> <img src="./media/06_cluster_tsne.png" width="100%">
</p>

<div style="page-break-before: always;"></div>

### Segmentation result interpretation:
<p align="center">
<img src="./media/06_cluster_radar.png" width="100%">
</p>
<p align="center">
<img src="./media/06_cluster_dashboard.png" width="100%">
</p>

Looking on Radars and Dashboard I could say the next:\
**Cluster 0: Fortune Catchers (Strategy Checkers)**:
- Bottom-level Deposits and Bets amount.
- Medium Activity from last date. Sporadic?
- Casino players.
- Highest profitability for Casino.\

    _**Actions**_: Cross-sell sports bets,\
    Personalized sports recommendations,\
    Low-barrier for seconds bets,\
    'Labubu' magnets? (as a rule, such people have the 'magical thinking').

**Cluster 1: Lookers**:
- Smallest sums of Deposits & Bets.
- Frequent Activity : Few days since last activity.\

    _**Actions**_: Increasing Bonus sum and Probability to win,\
    In-session free 'game' offers,\
    Low-barrier for firsts bets,\
    'Labubu' magnets?

**Cluster 2: Engaged Regulars (Bonus Hunters)**:
- Small amounts of Deposits, Bets and Revenues.
- Highest and Consistent activity in deposit & bets.
- Highest Bet/Win ratio.
- Medium Revenue/Deposits ratio.
- Slightly prefer Casino.\

    _**Actions**_:  Cross-sell sports to casino bettors (and vice versa),\
    Personalized sport to bet (or casino) recommendations,\
    Personalized additional promo offers,\
    Loyalty programs.

**Cluster 3: VIP Whales**:
- Highest Deposits amount:          Total sum of Deposits
- Highest Bets amount:              Total sum of Casino Bets + Total sum of Sports Bets
- Highest Nettos amount:            Total sum of Deposits - Total sum of Withdraws
- Highest Revenues amount:          Total sum of all Bets - Total sum of all Wins
- Frequent Activity:                Minimum days since last activity
- High Activity in Deposit & Bets.
- Attractive Revenue/Deposits ratio.
- Casino players.\

    _**Actions**_: White-glove service,\
    Personalized tracking,\
    Dedicated account management,\
    Exclusive promotions and offers.

<span style='color: blue;'>
* Yes, of course, in this particular dataset, cluster #3 could simply be error records (logs).
Further verification with data from other sources is necessary.
But for the purposes of this homework, I'll treat them as "the happy chikens with the golden eggs".
</span>

<div style="page-break-before: always;"></div>

---
## 4. - Modeling Task - Option A - Forecast monthly deposits.
Due our data contains a **time-stream** nature we will develop a **[LSTM neural net](https://medium.com/@ottaviocalzone/an-intuitive-explanation-of-lstm-a035eb6ab42c) for Time Series.**\
Our model will forecast at **player level** the **'deposit_sum'** for the next month eating data
from previous months represented as Time Series.\
As a length of our Time Series let's take 6 steps (6 months).\
** _to find an optimal number of steps needs some additional analysis, due that - simple half of year._
#### 4.1. Data Preparation and converting to Time Series mode:
- Take the previously cleaned data, on the `'date'` calculate `'month'`,
apply `df.groupby(["month", "user_id"]).agg(...)` and calculate
new aggregated columns.
For the simpler understanding we will split the final set of features onto 4 blocks:
```
Aggregated Values Block:
    'deposit_sum'
    'withdraw_sum'
    'all_bet_sum'       = casino_bet_amount + sports_bet_amount
    'all_win_sum'       = casino_win_amount + sports_win_amount
    'deposit_count'     (>0)
    'withdraw_count'
    'all_bet_count'
    'all_win_count'
    'deposit_avg'       (>0)
    'withdraw_avg'
    'all_bet_avg'
    'all_win_avg'
    'deposit_min'       (>0)
    'withdraw_min'
    'all_bet_min'
    'all_win_min'
    'deposit_max'
    'withdraw_max'
    'all_bet_max'
    'all_win_max'

Month's Activity Block:
    'days_active_count'             : Active days in this month count
    'days_active_max_seq'           : Max len of consecutive active days in this month
    'days_max_btw_deposit'          : Max gap in days between deposits (through all time)
    'deposit_act_freq'              = 'deposit_count' / 30.4
    'withdraw_act_freq'
    'all_bet_act_freq'
    'all_win_act_freq'

Month's Ratios Block:
    'days_active_ratio'             = 'days_active_count' / 30.4
    'deposit_withdraw_ratio'        = 'deposit_sum' / 'withdraw_sum'
    'deposit_all_bet_ratio'         = 'deposit_sum' / 'all_bet_sum'
    'deposit_all_win_ratio'         = 'deposit_sum' / 'all_win_sum'
    'deposit_income_ratio'          = 'deposit_sum' / ('all_bet_sum' - 'all_win_sum')
    'all_bet_win_ratio'             = 'all_bet_sum' / 'all_win_sum'
    'deposit_withdraw_diff'         = 'deposit_sum' - 'withdraw_sum'
    'all_bet_win_diff'              = 'all_bet_sum' - 'all_win_sum'

Cumulative Info Block:
    'deposit_sum_first_month'       : Total sum of 'deposit_amount' in the first month
    'deposit_first'                 : Just first non-zero value of 'deposit_amount'
    'months_span_count'             : Months amount from first record

Other Columns:
    'brand'                         : will be treatted as Categorical feature
    'user_affiliate_id'             : will be treatted as Categorical feature
```
A process of converting a tabular data to Time Series representation is little bit sophisticated.
Here is the main idea shown on simple univariate subsequence of data:\
Initail Tabular Subsequence: `[10, 20, 30, 40, 50, 60, 70, 80, 90]`\
The same data inverted into a **Time Series** format with **time steps = 3**:
```
[10 20 30] 40
[20 30 40] 50
[30 40 50] 60
[40 50 60] 70
[50 60 70] 80
[60 70 80] 90
```

#### 4.2. Model Development Design:
- 73% - TRAIN set contains 57,977 rows for 22244 unique players.
- 12% - VALIDATION set contains 10,232 rows for 7271 unique players.
- 15% - TEST set (only for final model assessment) contains 12,038 rows for 8193 unique players.

<div style="page-break-before: always;"></div>

#### 4.3. Model Architecture:
All Numeric features are Normalized. All Categorical features are ONE-HOT Encoded.
Then it joined together and fed to LSTM layer.
Aiming a simpleness we will use only one LSTM layer and two Dense layers.
<p align="center">
<img src="./media/07_lstm_model.png" width="100%">
</p>


#### 4.4. Model Training & Performance on unseen Test data:
<p align="center">
<img src="./media/07_lstm_history.png" width="100%">
</p>

<div style="page-break-before: always;"></div>

```
==================================================
MODEL PERFORMANCE METRICS
==================================================
Mean Absolute Error (MAE):              1.096006
Mean Squared Error (MSE):               465.484778
Root Mean Squared Error (RMSE):         21.575096
Mean Residual:                          0.596704
Std Dev of Residuals:                   21.566843
Min Residual:                           -39.648724
Max Residual:                           1707.708005
==================================================
```
<p align="center">
<img src="./media/07_lstm_performance.png" width="100%">
</p>


---
## 5. Describe how you would implement your solution in a real production environment.
###
To push **'Monthly Deposit Prediction Model'** from MVP to real money-making assistant
for real business operations, I would offer to build kind of an 'automated assembly line'.
Here is the simplified 4-step process:

**1. The Income Data Stream:**\
The model needs the most recent history of every player to make a prediction.
It's needed to set up an automated system that gathers the last months data for every player
and cleans it up so the model can eat it.

**2. The Monthly Prediction Run:**\
Since model predict monthly sums, wwe don’t need the model running every second.
Instead, we set up a Monthly Batch Process. On the 1st of every month,
the system automatically feeds the players data into the model.
The model then generates a list of "Expected Deposit Sums" for every player for the coming 30 days.

**3. The Results Delivering:**\
A prediction should be useful. We should be able see it. We should be able use it futher and in other processes.
For it we connect the model's output to the dashboards and other stuff we already use:

- VIPs Support Managers: A dashboard shows which high-value players are predicted to spend less, so managers can reach out with a personal call.
- Marketing: The predictions go into CRM so it can automatically send special offers to "high-value" players.
- Finance: The total of all predictions gives  a forecast of the revenue expected for the month.
- Management: The predictions show up in a dashboard (like Tableau or PowerBI) to help drive a company revenue for the next month.
-  Other AI \ ML models in company. Predictions could be used in different models and datasets.

**4. Quality Control:**\
Player behavior can changes over time.
Every month, the system should automatically compares what the model predicted vs. what players actually deposited.
Also we should to monitor incoming feature distributions for data drift detection and model re-training,
to model performance "actually updated".

----
## 6. Conclusions & Recommendations.
### Key Findings:
- Super High (skew): 1% of players bring a big revenue. Looks like they play rare but big bets.
- Springs: There are a decent set of players who play by small, but do it consistently and thus generate a good money.
- Lookers: It looks like they are random people just using referral links.
- Dream Catchers or Testers: A common person who dreams to hit the jackpot or a guy who outwatched a "successful TikTok" and decided to test a strategy for successful success.

### Possible Actions:
- Personalized tracking & Dedicated account management for Whales (Cluster 3).
- VIP segment requires dedicated retention strategy.
- Casual players could represent untapped growth potential.

### Improvement Potential :
- First of all, huge residuals are visible. These errors goes from players from **Cluster 3**.\
Hence the conclusion: a **separate cluster** means a **separate model**.
- More data & more features:
    - Player Attributes:
        - Social\Demographics (age, location, income level, ...).
    - Behavioral Data:
        - Session-level activity (game choices, bet patterns).
        - ? Device and channel usage.
        - Logs of interactions with customer support.
    - Financial Details:
        - Payment methods.
    - External Data:
        - Sporting events calendar (for sports betting correlation).
- More optimal model, architecture & inference:
    - Due huge data skewing to use a log-transformation might make sense.
    - Attention mechanisms could catch invisible patterns.
    - Graph neural networks for player similarity and communities.
    - Explainability Dashboard:
        - SHAP values for individual predictions.
        - Feature importance visualization for stakeholders.

---
#### Project's folders structure.
```
[mg-hw-ventureslab]
├── data             <- Contains data sources for project and treated data.
├── media            <- Pictures and other stuff for docs & README.
├── reports          <- EDA and other generated reports reside here.
├── src              <- Source code & scripts of this project.
│   ├── data_brand_affiliate_diff.py <- Brand vs. Affiliates analysis.
│   ├── data_clean.py                <- Data cleaning.
│   ├── data_prepare_cluster.py      <- Data preparation for futher clustering.
│   ├── data_prepare_forecast.py     <- Data aggregation for futher Time Series modeling.
│   ├── dev_model_kmeans.py          <- KMeans clustering model.
│   ├── dev_model_lstm.py            <- LSTM (Keras) model for Time Series.
│   └── sql_assessment.sql           <- SQL assessment queries.
├── tracks                           <- Shed for tracking and logging the model training process.
└── README
```
