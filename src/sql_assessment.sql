-- SQL Assessment
-- This exercise aims to evaluate your proficiency in SQL,
-- which you would typically utilize in your day-to-day work.
-- Feel free to employ any SQL version you are most familiar with.
-- The questions are based on the 2 tables in the images below.


-- Write a SQL query that, when executed, retrieves all players who made a deposit within the last 14 days from the current date.
SELECT DISTINCT player_id
FROM transactions
WHERE transaction_type = 'Deposit'
	AND date >= (CURRENT_DATE - interval '14' day);


--Write a query which sums transaction amount by date and PSP. There should be a column that sums deposits, another which sums withdrawals. Withdrawals should also be negative.
SELECT
    date,
    psp,
    SUM(CASE WHEN transaction_type = 'Deposit' THEN amount ELSE 0 END) AS sum_deposits,
    SUM(CASE WHEN transaction_type = 'Withdraw' THEN -amount ELSE 0 END) AS sum_withdrawals
FROM transactions
GROUP BY date, psp
ORDER BY date, psp;


-- Write a query that sums and counts deposits per Affiliate
WITH unique_players_by_aff AS (
    SELECT
        DISTINCT user_id,
        affiliate
        FROM players
        )
SELECT
	p.affiliate,
	COUNT(DISTINCT(p.user_id)) AS count_players,
	SUM(t.amount) AS sum_deposits,
	COUNT(t.amount) AS count_deposits
FROM unique_players_by_aff p
LEFT JOIN transactions t
ON p.user_id = t.player_id
WHERE t.transaction_type = 'Deposit'
GROUP BY affiliate;


--Write a query that displays the most recent information for all players
SELECT DISTINCT ON (p.user_id)
    p.user_id,
    p.registration_date,
    p.affiliate,
    p.city,
    p.date_modified as date_modified_last,
    t.date AS transaction_date_last,
    t.transaction_id as transaction_id_last,
    t.psp as transaction_psp_last,
    t.amount AS transaction_amount_last,
    t.transaction_type AS transaction_type_last
FROM players p
LEFT JOIN transactions t ON p.user_id = t.player_id
ORDER BY p.user_id, p.date_modified DESC, t.date DESC;


--Describe some checks you would perform to ensure data quality after running
--a query or inserting data into a table?
"""
1. Row Count Validation:
    Verify the number of rows returned matches expectations.
    Check for unexpected duplicates or missing rows.
    Compare counts before and after operations.
2. Null Value Checks:
    Identify columns with unexpected NULL values.
    Ensure required fields are populated.
3. Strings\Categorical Fields Validation:
    Check for unexpected values.
4. Data Type and Format Validation:
    Verify dates are in correct format and TZ.
    Check numeric fields don't contain unexpected values.
    Validate (CASE WHEN) infer expected data types.
5. Suspicious Outliers:
    Verify amounts fall within reasonable ranges.
    Check for outliers or anomalies (out of reasonable ranges).
6. Joinings Integrity:
    Ensure tabels' keys reference valid records.
    Check for joining directions.
7. Consistency Checks:
    Compare aggregated results with expected totals (totals, first/last, min/max).
    Reconcile with data of previous requests\reports.
    Cross-check with related tables.
8. Business & Common Logic Validation:
    Check transaction sequences make sense.
    Validate against known business rules.
9. Post-Insert Verification:
    Verify and ensure inserted data appears correctly.
    Check timestamps and TZ
"""
