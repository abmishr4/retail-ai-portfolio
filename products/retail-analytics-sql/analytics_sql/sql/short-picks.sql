-- Store-node allocations by order day, node, SKU and fiscal vintage.
-- Match eight fiscal weeks to LY. Sum units before computing store rates.
WITH days AS (
    SELECT date, date_ly FROM dim_calendar
    WHERE week_end BETWEEN $as_of-49 AND $as_of AND date<=$as_of
), matched AS (
    SELECT date AS trading_day, date AS source_day, 'TY' AS vintage FROM days
    UNION ALL SELECT date, date_ly, 'LY' FROM days
)
SELECT trading_day, source_day, vintage, ship_node AS store_id, sku_id,
    SUM(allocated_units) AS allocated, SUM(fulfilled_units) AS fulfilled,
    SUM(short_units) AS short_units,
    SUM(CASE WHEN short_reason='INVENTORY_NOT_FOUND' THEN short_units ELSE 0 END) AS inventory_short
FROM matched JOIN fact_shipment_lines ON source_day=order_date
WHERE ship_node<900
GROUP BY trading_day,source_day,vintage,ship_node,sku_id

