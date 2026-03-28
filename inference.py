import argparse
import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.preprocessing import LabelEncoder
warnings.filterwarnings('ignore')

def load_model():
    """Load the trained XGBoost model and LabelEncoder securely from disk."""
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, le

def engineer_features(df):
    """
    Replicate the exact Feature Engineering pipeline utilized during training.
    Strictly matches the features created in Notebook 2 - Section 1.
    """
    df = df.copy()
    
    # 1. Handle NaNs using median replacement strategy
    df['PM2.5'] = df['PM2.5'].fillna(df['PM2.5'].median())
    df['NO2'] = df['NO2'].fillna(df['NO2'].median())
    
    # 2. Extract Temporal Features
    df['month'] = pd.to_datetime(df['Date']).dt.month
    
    # 3. Engineer Interactions
    df['PM2.5_NO2_ratio'] = df['PM2.5'] / (df['NO2'] + 1e-5)
    
    # 4. Independent Categorical Encoding (Zero-Crash Fallback for unseen values)
    KNOWN_CITIES = ['Ahmedabad', 'Amaravati', 'Amritsar', 'Bengaluru', 'Brajrajnagar', 
                    'Chennai', 'Delhi', 'Gurugram', 'Guwahati', 'Hyderabad', 'Jaipur', 
                    'Jorapokhar', 'Kolkata', 'Lucknow', 'Mumbai', 'Patna', 'Talcher', 
                    'Thiruvananthapuram', 'Visakhapatnam']
    KNOWN_SEASONS = ['Monsoon', 'Post-Monsoon', 'Pre-Monsoon', 'Winter']
    
    # Safely anchor to training distribution arrays to prevent inference mapping shifts
    le_city = LabelEncoder().fit(KNOWN_CITIES)
    df['City'] = df['City'].apply(lambda x: x if x in KNOWN_CITIES else KNOWN_CITIES[0]) 
    df['City_encoded'] = le_city.transform(df['City'].astype(str))
    
    le_season = LabelEncoder().fit(KNOWN_SEASONS)
    df['season'] = df['season'].apply(lambda x: x if x in KNOWN_SEASONS else KNOWN_SEASONS[0])
    df['season_encoded'] = le_season.transform(df['season'].astype(str))
    
    FEATURE_COLS = ['PM2.5', 'NO2', 'month', 'season_encoded', 'City_encoded', 'PM2.5_NO2_ratio']
    return df[FEATURE_COLS].astype(float).values

if __name__ == '__main__':
    # Build robust CLI parser requirement
    parser = argparse.ArgumentParser(description="AQI Prediction Inference Script")
    parser.add_argument('--input', required=True, help='Path to input test CSV file')
    parser.add_argument('--output', default='test_output.csv', help='Path to output submission CSV file')
    args = parser.parse_args()
    
    print("⏳ Loading model and encoders from disk...")
    model, le = load_model()
    
    print(f"📖 Reading input dataset: {args.input}")
    test_df = pd.read_csv(args.input)
    
    print("⚙️ Executing strict Feature Engineering pipelines...")
    X_test = engineer_features(test_df)
    
    print("📈 Predicting the Air Quality Index (AQI_Bucket)...")
    preds_encoded = model.predict(X_test)
    preds_labels = le.inverse_transform(preds_encoded)
    
    # Construct exact 4-column output frame requirements
    test_output = pd.DataFrame({
        'City': test_df['City'],
        'StationId': test_df['StationId'],
        'Date': pd.to_datetime(test_df['Date']).dt.strftime('%Y-%m-%d'),
        'AQI_Bucket': preds_labels
    })
    
    # Save the standardized index-free CSV
    test_output.to_csv(args.output, index=False)
    print(f"✅ Success! Predictions safely exported to: {args.output}")
