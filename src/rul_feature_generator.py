
def prepare_rul_features(data, sensor_features, feature_columns):

    prepared_data = data.copy()

    # Calculate changes over the previous 30 cycles
    for sensor in sensor_features:
        prepared_data[f"{sensor}_change_30"] = (
            prepared_data.groupby("unit_number")[sensor]
            .diff(periods=30)
        )

    # Create missing-history indicators
    temporal_features = [
        f"{sensor}_change_30"
        for sensor in sensor_features
    ]

    for feature in temporal_features:
        prepared_data[f"{feature}_missing"] = (
            prepared_data[feature].isna().astype(int)
        )

    # Replace unavailable changes with zero
    prepared_data[temporal_features] = (
        prepared_data[temporal_features].fillna(0)
    )

    # Return features in the exact model input order
    return prepared_data[feature_columns].copy()
