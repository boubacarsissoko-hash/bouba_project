SELECT "bike_type", SUM(DATEDIFF('minute', "start_time", "end_time")) AS "total_time_minutes"
FROM "PUBLIC"."node-af1d51e2_BIKE_BIKE_TRIP_ROUTE_PREPARED_JOINED_WEATHER_SCORED"
WHERE "bike_type" IN ('electric_bike', 'classic_bike')
GROUP BY "bike_type"
ORDER BY "bike_type";