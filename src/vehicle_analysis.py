"""
AutoScope - Combined Vehicle Analysis Engine
"""

from src.prediction import predict_car_price
from src.clustering import predict_vehicle_segment
from src.data_loader import load_report


def get_segment_profile(cluster_id):

    profiles = load_report("cluster_profiles.csv")

    selected_profile = profiles.loc[
        profiles["Cluster_ID"] == cluster_id
    ]

    if selected_profile.empty:
        raise ValueError(
            f"Profile not found for cluster {cluster_id}."
        )

    return selected_profile.iloc[0].to_dict()


def analyze_vehicle(vehicle_data):

    price_result = predict_car_price(vehicle_data)

    clustering_input = {
        "price": price_result["predicted_price"],
        "year": vehicle_data["year"],
        "mileage": vehicle_data["mileage"],
        "tax": vehicle_data["tax"],
        "mpg": vehicle_data["mpg"],
        "engineSize": vehicle_data["engineSize"]
    }

    segment_result = predict_vehicle_segment(
        clustering_input
    )

    segment_profile = get_segment_profile(
        segment_result["cluster_id"]
    )

    return {
        "vehicle": dict(vehicle_data),
        "price_prediction": price_result,
        "market_segmentation": segment_result,
        "segment_profile": segment_profile
    }