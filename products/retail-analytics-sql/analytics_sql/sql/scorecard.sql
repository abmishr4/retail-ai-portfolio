-- One row per period, vintage and scope. Daily rows support trend charts.
-- Match each trading day to fiscal LY before aggregating. Count distinct
-- orders within scope and keep traffic separate from department detail.
-- 'Yesterday' is the as-of date itself: the latest day with complete data.
WITH anchor AS (
    SELECT * FROM dim_calendar WHERE date = $as_of
), periods AS (
    SELECT 'Yesterday' AS period, date AS first_day, date AS last_day FROM anchor
    UNION ALL SELECT 'WTD', week_start, date FROM anchor
    UNION ALL SELECT 'MTD', MIN(c.date), $as_of FROM dim_calendar c
        JOIN anchor a ON c.fiscal_month_id = a.fiscal_month_id
    UNION ALL SELECT 'QTD', MIN(c.date), $as_of FROM dim_calendar c
        JOIN anchor a ON c.fiscal_year = a.fiscal_year AND c.fiscal_quarter = a.fiscal_quarter
    UNION ALL SELECT 'YTD', MIN(c.date), $as_of FROM dim_calendar c
        JOIN anchor a ON c.fiscal_year = a.fiscal_year
), dates AS (
    SELECT period, date, date_ly FROM periods JOIN dim_calendar ON date BETWEEN first_day AND last_day
), matched AS (
    SELECT period, date AS trading_day, 'TY' AS vintage, date AS source_day FROM dates
    UNION ALL SELECT period, date, 'LY', date_ly FROM dates
), sales AS (
    SELECT order_date, department_name, channel AS source,
        SUM(sales) AS enterprise, SUM(sales-cost) AS margin,
        SUM(CASE WHEN channel='STORE' THEN sales ELSE 0 END) AS store_sales,
        SUM(CASE WHEN channel='ONLINE' THEN sales ELSE 0 END) AS online_sales,
        SUM(CASE WHEN channel='ONLINE' THEN units ELSE 0 END) AS online_units,
        COUNT(DISTINCT CASE WHEN channel='ONLINE' THEN order_id END) AS online_orders
    FROM fact_order_lines JOIN dim_class USING(class_id)
    WHERE order_date IN (SELECT source_day FROM matched)
    GROUP BY GROUPING SETS ((order_date),(order_date,department_name,channel))
), traffic AS (
    SELECT date, SUM(visits) AS visits, SUM(orders) AS orders FROM fact_web_traffic GROUP BY date
), rows_by_day AS (
    SELECT m.*, s.*, CASE WHEN department_name IS NULL THEN visits END AS visits,
        CASE WHEN department_name IS NULL THEN orders END AS traffic_orders
    FROM matched m JOIN sales s ON source_day = order_date
    LEFT JOIN traffic t ON t.date = source_day
)
SELECT period, vintage, department_name, source,
    CASE WHEN GROUPING(trading_day)=0 THEN trading_day END AS trend_date,
    COUNT(DISTINCT source_day) AS days, MIN(source_day) AS first_day, MAX(source_day) AS last_day,
    SUM(enterprise) AS enterprise, SUM(store_sales) AS store_sales, SUM(online_sales) AS online_sales,
    SUM(margin) AS margin, SUM(margin)/NULLIF(SUM(enterprise),0) AS gm_rate,
    SUM(online_units) AS online_units, SUM(online_orders) AS online_orders,
    SUM(visits) AS visits, SUM(traffic_orders)/NULLIF(SUM(visits),0) AS conversion
FROM rows_by_day
GROUP BY GROUPING SETS ((period,vintage,department_name,source),
    (period,vintage,department_name,source,trading_day))
HAVING GROUPING(trading_day)=1 OR (period='YTD' AND department_name IS NULL)

