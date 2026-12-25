-- Active offline SKU with stock and positive store sales over 90 days.
-- Estimate opportunity using class channel mix. Route exceptions separately.
WITH stock AS (
    SELECT sku_id, SUM(on_hand_units) AS stock FROM fact_inventory_snapshot
    WHERE location_type='STORE' GROUP BY sku_id HAVING SUM(on_hand_units)>0
), sales AS (
    SELECT sku_id, class_id,
        SUM(CASE WHEN channel='STORE' THEN sales ELSE 0 END) AS store_sales,
        SUM(CASE WHEN channel='ONLINE' THEN sales ELSE 0 END) AS online_sales,
        SUM(CASE WHEN channel='STORE' AND price_type='CLEARANCE' THEN sales ELSE 0 END) AS clearance
    FROM fact_order_lines WHERE order_date BETWEEN $as_of-89 AND $as_of GROUP BY sku_id,class_id
), mix AS (
    SELECT class_id, SUM(online_sales)/NULLIF(SUM(store_sales),0) AS factor
    FROM sales GROUP BY class_id
), gaps AS (
    SELECT s.sku_id, p.style_id, p.style_name, c.class_name, stock, store_sales,
        CASE WHEN c.drop_ship THEN 'Vendor' WHEN clearance>0 THEN 'Clearance' ELSE 'Core' END AS queue,
        store_sales*factor AS missed_sales
    FROM sales s JOIN mix USING(class_id) JOIN stock USING(sku_id)
    JOIN dim_online_catalog o USING(sku_id) JOIN dim_product p ON p.sku_id=s.sku_id
    JOIN dim_class c ON c.class_id=s.class_id
    WHERE o.is_active AND NOT o.is_online AND store_sales>0
)
SELECT ROW_NUMBER() OVER (ORDER BY missed_sales DESC,sku_id) AS priority, gaps.* FROM gaps
ORDER BY priority

