library(dataiku)

# Recipe inputs
bike_trip_route_prepared_joined_weather_filtered <- dkuReadDataset("bike_trip_route_prepared_joined_weather_filtered", samplingMethod="head", nbRows=100000)

# Compute recipe outputs from inputs
# TODO: Replace this part by your actual code that computes the output, as a R dataframe or data table
testR <- bike_trip_route_prepared_joined_weather_filtered # For this sample code, simply copy input to output


# Recipe outputs
dkuWriteDataset(testR,"testR")
