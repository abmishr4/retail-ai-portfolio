-- Fourteen fiscal order weeks by hierarchy, fulfillment type, status and node.
-- Include cancellations to retain the full allocated denominator.
SELECT week_end, fiscal_week_id, division_name, department_name, class_name,
    status, fulfillment_type, ship_node, SUM(allocated_units) AS allocated,
    SUM(fulfilled_units) AS fulfilled, SUM(short_units) AS short_units
FROM fact_shipment_lines JOIN dim_calendar ON date=order_date
JOIN dim_product USING(sku_id)
WHERE week_end BETWEEN $as_of-91 AND $as_of AND order_date<=$as_of
GROUP BY week_end,fiscal_week_id,division_name,department_name,class_name,status,fulfillment_type,ship_node
ORDER BY week_end

